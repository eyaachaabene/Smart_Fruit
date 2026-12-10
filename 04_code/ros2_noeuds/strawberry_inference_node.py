#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import base64, json, io, threading, time
import numpy as np
import cv2
import pupil_apriltags as apriltag
from collections import deque

# ── AprilTag calibration ─────────────────────────────────────────────
# Localization is done in two steps:
#   1. camera pixel -> board mm, with a homography on the real board geometry
#   2. board mm -> robot mm, by bilinear interpolation between the 4 taught
#      robot positions of the tag corners
# Step 2 passes exactly through every taught corner, so it also absorbs any
# distortion between commanded and physical robot positions.

# Board: 160 x 260 mm sheet, AprilTags 29 x 29 mm in its corners.
# Board frame: x = tag1 -> tag3, y = tag1 -> tag0 (same as strawberry_localisation).
BOARD_WIDTH_MM  = 160.0
BOARD_LENGTH_MM = 260.0
BOARD_MARGIN_MM = 20.0  # detections farther outside the board are rejected
TAG_BOARD_CORNERS = {
    0: (0.0,            BOARD_LENGTH_MM),
    1: (0.0,            0.0),
    2: (BOARD_WIDTH_MM, BOARD_LENGTH_MM),
    3: (BOARD_WIDTH_MM, 0.0),
}

# Robot-frame (x, y) in mm (MoveIt "world" frame) of the same tag corners:
# the positions that, sent on /robot_cmd, put the gripper tip on that corner.
# Computed from the taught joint poses with the URDF forward kinematics, with
# joint_arm3_greifer divided by 4 (its /joint_states value is 4x too large,
# see steps_per_rad in stm32_calibration.yaml). Verified for tag 0; if the arm
# misses another corner, correct that corner's value here.
TAG_ROBOT_CORNERS = {
    0: (  95.2, 189.6),
    1: (  56.7,  44.1),
    2: (-103.9, 206.8),
    3: ( -89.1,  66.6),
}
TABLE_Z_MM = -56.0  # board surface height (mean z of the 4 taught tag corners)

TAG_OUTER_CORNER_IDX = {
    0: 2,
    1: 3,
    2: 2,
    3: 2,
}

# ── Median smoothing buffer (last 5 valid positions) ─────────────────
_position_buffer = deque(maxlen=5)
POSITION_JUMP_MM = 15.0  # a reading this far from the median resets the buffer

INITIAL_JOINT_NAMES = [
    "joint_basis_arm1",
    "joint_arm1_arm2",
    "joint_arm2_arm3",
    "joint_arm3_greifer",
]
INITIAL_JOINT_POSITION = [
   -3.0832678711704635,
   -0.26179381119430334,
   -0.41887009791088536,
   -0.6282722513089005,
]


def get_preprocessed_images(gray):
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    h, w   = gray.shape
    up     = cv2.resize(gray, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
    return [
        ("raw",             gray),
        ("clahe",           clahe.apply(gray)),
        ("sharp",           cv2.filter2D(gray, -1, kernel)),
        ("otsu",            cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
        ("adaptive",        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 10)),
        ("upscale2x",       up),
        ("upscale2x+clahe", clahe.apply(up)),
        ("histeq",          cv2.equalizeHist(gray)),
        ("blur3",           cv2.GaussianBlur(gray, (3,3), 0)),
        ("morph_close",     cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)))),
    ]


def detect_tags(img_bgr):
    gray     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    variants = get_preprocessed_images(gray)
    param_sets = [
        dict(quad_decimate=1.0, quad_sigma=0.0, refine_edges=True,  decode_sharpening=0.25),
        dict(quad_decimate=1.0, quad_sigma=0.8, refine_edges=True,  decode_sharpening=0.25),
        dict(quad_decimate=1.0, quad_sigma=0.0, refine_edges=False, decode_sharpening=0.5),
        dict(quad_decimate=1.5, quad_sigma=0.5, refine_edges=True,  decode_sharpening=0.25),
        dict(quad_decimate=2.0, quad_sigma=0.0, refine_edges=True,  decode_sharpening=0.0),
    ]
    best = {}
    for params in param_sets:
        detector = apriltag.Detector(families="tag36h11", nthreads=4, **params)
        for name, img in variants:
            try:
                results = detector.detect(img)
            except Exception:
                continue
            scale = 0.5 if "upscale2x" in name else 1.0
            for r in results:
                tid    = r.tag_id
                margin = r.decision_margin
                if tid not in best or margin > best[tid][1]:
                    if scale != 1.0:
                        r.corners = r.corners * scale
                        r.center  = r.center  * scale
                    best[tid] = (r, margin)
        if len(best) >= 4:
            break
    return [v[0] for v in best.values()]


def build_homography(detections):
    """Homography camera pixel -> board mm."""
    cam_pts, board_pts = [], []
    for det in detections:
        tid = det.tag_id
        if tid not in TAG_OUTER_CORNER_IDX:
            continue
        ci = TAG_OUTER_CORNER_IDX[tid]
        cam_pts.append(det.corners[ci])
        board_pts.append(TAG_BOARD_CORNERS[tid])
    H, _ = cv2.findHomography(
        np.array(cam_pts, dtype=np.float32),
        np.array(board_pts, dtype=np.float32),
        cv2.RANSAC, 5.0
    )
    return H


def pixel_to_board(H, px, py):
    pt  = np.array([[[float(px), float(py)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    return float(out[0,0,0]), float(out[0,0,1])


def board_to_robot(bx, by):
    """Bilinear interpolation between the taught tag corners (board mm -> robot mm).
    The board point must already be clamped onto the board."""
    u = bx / BOARD_WIDTH_MM
    v = by / BOARD_LENGTH_MM
    p1, p3 = np.array(TAG_ROBOT_CORNERS[1]), np.array(TAG_ROBOT_CORNERS[3])
    p0, p2 = np.array(TAG_ROBOT_CORNERS[0]), np.array(TAG_ROBOT_CORNERS[2])
    p = (1 - u) * (1 - v) * p1 + u * (1 - v) * p3 + (1 - u) * v * p0 + u * v * p2
    return float(p[0]), float(p[1])


def get_smoothed_position(rx, ry):
    """Add to buffer and return median of last 5 readings."""
    # Strawberry moved: drop readings from the old spot, or the median would
    # keep reporting where it was (the sorter acts on the first result).
    if _position_buffer:
        mx = float(np.median([p[0] for p in _position_buffer]))
        my = float(np.median([p[1] for p in _position_buffer]))
        if np.hypot(rx - mx, ry - my) > POSITION_JUMP_MM:
            _position_buffer.clear()
    _position_buffer.append((rx, ry))
    xs = [p[0] for p in _position_buffer]
    ys = [p[1] for p in _position_buffer]
    return round(float(np.median(xs)), 2), round(float(np.median(ys)), 2)


# ── ROS2 Node ────────────────────────────────────────────────────────
class StrawberryInferenceNode(Node):
    def __init__(self):
        super().__init__('strawberry_inference_node')
        self.result_pub = self.create_publisher(String, '/strawberry/result', 10)
        self.trajectory_pub = self.create_publisher(
            JointTrajectory, '/planned_trajectory', 10)
        self.latest_joint_positions = {}
        self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)

        self.move_to_initial_position()

        self.device = torch.device("cpu")

        self.validation_enabled = self.declare_parameter(
            "validation_enabled", False).value
        self.validation_expected_x_mm = self.declare_parameter(
            "validation_expected_x_mm", 0.0).value
        self.validation_expected_y_mm = self.declare_parameter(
            "validation_expected_y_mm", 0.0).value
        self.validation_tolerance_mm = self.declare_parameter(
            "validation_tolerance_mm", 10.0).value

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(1280, 2)
        )
        model.load_state_dict(torch.load(
            "/home/robopi2/strawberry_best.pth",
            map_location=self.device))
        model.eval()
        self.model = model.to(self.device)

        self.classes = ["fresh", "rotten"]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        self.mqtt_client = mqtt.Client()
        self.mqtt_client.on_message = self.on_mqtt_message
        self.mqtt_client.connect("192.168.42.53", 1883)
        self.mqtt_client.subscribe("strawberry/detection")
        thread = threading.Thread(target=self.mqtt_client.loop_forever, daemon=True)
        thread.start()
        for tid in sorted(TAG_ROBOT_CORNERS):
            x, y = TAG_ROBOT_CORNERS[tid]
            self.get_logger().info(f"Tag {tid} corner: ({x:.1f}, {y:.1f}) mm")
        self.get_logger().info("Strawberry inference node ready.")

    def joint_state_callback(self, msg):
        self.latest_joint_positions.update(zip(msg.name, msg.position))

    def move_to_initial_position(self):
        timeout = time.monotonic() + 15.0
        while (self.trajectory_pub.get_subscription_count() == 0 or
               not all(name in self.latest_joint_positions
                       for name in INITIAL_JOINT_NAMES)):
            if time.monotonic() >= timeout:
                raise RuntimeError(
                    "Timed out waiting for /planned_trajectory subscriber "
                    "and initial /joint_states feedback")
            rclpy.spin_once(self, timeout_sec=0.1)

        current = [
            self.latest_joint_positions[name] for name in INITIAL_JOINT_NAMES
        ]
        if all(abs(position - target) <= 0.02
               for position, target in zip(current, INITIAL_JOINT_POSITION)):
            self.get_logger().info(
                "Robot is already at the initial AprilTag position.")
            return

        trajectory = JointTrajectory()
        trajectory.joint_names = INITIAL_JOINT_NAMES

        start = JointTrajectoryPoint()
        start.positions = current
        start.time_from_start.sec = 0

        target = JointTrajectoryPoint()
        target.positions = INITIAL_JOINT_POSITION
        target.time_from_start.sec = 4

        trajectory.points = [start, target]
        self.trajectory_pub.publish(trajectory)
        self.get_logger().info(
            "Moving robot to the initial AprilTag position before starting "
            "strawberry detection.")

        timeout = time.monotonic() + 20.0
        while time.monotonic() < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            if all(
                abs(self.latest_joint_positions.get(name, float("inf")) - goal)
                <= 0.02
                for name, goal in zip(INITIAL_JOINT_NAMES, INITIAL_JOINT_POSITION)
            ):
                self.get_logger().info(
                    "Robot reached the initial AprilTag position.")
                return

        raise RuntimeError(
            "Robot did not reach the initial AprilTag position; "
            "strawberry detection will not start")

    def on_mqtt_message(self, client, userdata, msg):
        try:
            data      = json.loads(msg.payload)
            img_bytes = base64.b64decode(data["image"])
            img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img_bgr   = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

            # ── AprilTag detection + homography ──────────────────────
            detections = detect_tags(img_bgr)
            detected_ids = {det.tag_id for det in detections}
            required_ids = set(TAG_ROBOT_CORNERS)
            if not required_ids.issubset(detected_ids):
                missing_ids = sorted(required_ids - detected_ids)
                self.get_logger().warn(
                    f"LOCALIZATION CHECK: FAIL; missing AprilTags {missing_ids} — "
                    "skipping frame")
                return

            H  = build_homography(detections)
            if H is None or not np.isfinite(H).all():
                self.get_logger().error(
                    "LOCALIZATION CHECK: FAIL; could not build a finite homography")
                return

            cx = float(data["centerX"])
            cy = float(data["centerY"])
            bx, by = pixel_to_board(H, cx, cy)
            if not np.isfinite([bx, by]).all():
                self.get_logger().error(
                    "LOCALIZATION CHECK: FAIL; calculated position is not finite")
                return
            if not (-BOARD_MARGIN_MM <= bx <= BOARD_WIDTH_MM + BOARD_MARGIN_MM and
                    -BOARD_MARGIN_MM <= by <= BOARD_LENGTH_MM + BOARD_MARGIN_MM):
                self.get_logger().warn(
                    f"LOCALIZATION CHECK: FAIL; strawberry at board ({bx:.1f}, {by:.1f}) mm "
                    "is outside the board — skipping frame")
                return
            # Keep the strawberry on the board
            bx = min(max(bx, 0.0), BOARD_WIDTH_MM)
            by = min(max(by, 0.0), BOARD_LENGTH_MM)
            rx, ry = board_to_robot(bx, by)
            robot_x, robot_y = get_smoothed_position(rx, ry)

            if self.validation_enabled:
                error_mm = float(np.hypot(
                    rx - self.validation_expected_x_mm,
                    ry - self.validation_expected_y_mm))
                status = "PASS" if error_mm <= self.validation_tolerance_mm else "FAIL"
                self.get_logger().info(
                    f"LOCALIZATION CHECK: {status}; "
                    f"expected=({self.validation_expected_x_mm:.1f}, "
                    f"{self.validation_expected_y_mm:.1f}) mm, "
                    f"measured=({rx:.1f}, {ry:.1f}) mm, "
                    f"error={error_mm:.1f} mm, "
                    f"tolerance={self.validation_tolerance_mm:.1f} mm")
            # ─────────────────────────────────────────────────────────

            # ── EfficientNet inference ────────────────────────────────
            x, y, w, h = int(data["x"]), int(data["y"]), int(data["width"]), int(data["height"])
            img_cropped = img.crop((x, y, x + w, y + h))
            tensor      = self.transform(img_cropped).unsqueeze(0).to(self.device)

            with torch.no_grad():
                output     = self.model(tensor)
                probs      = torch.softmax(output, dim=1)[0]
                pred       = torch.argmax(probs).item()
                confidence = round(probs[pred].item(), 3)

            label = self.classes[pred]

            result = json.dumps({
                "label":      label,
                "confidence": confidence,
                "centerX":    cx,
                "centerY":    cy,
                "board_x_mm": round(bx, 2),
                "board_y_mm": round(by, 2),
                "robot_x_mm": robot_x,
                "robot_y_mm": robot_y,
                "robot_z_mm": TABLE_Z_MM,
            })

            ros_msg      = String()
            ros_msg.data = result
            self.result_pub.publish(ros_msg)
            self.get_logger().info(
                f"→ {label} ({confidence}) "
                f"pixel=({cx:.1f},{cy:.1f}) "
                f"board=({bx:.1f} mm, {by:.1f} mm) "
                f"robot=({robot_x} mm, {robot_y} mm)"
            )

        except Exception as e:
            self.get_logger().error(f"Inference error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = StrawberryInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == '__main__':
    main()
