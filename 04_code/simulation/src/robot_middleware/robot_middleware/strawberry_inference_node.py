#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import base64, json, io, threading, time, os
import numpy as np
import cv2
import pupil_apriltags as apriltag
from collections import deque
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# ── Roboflow config ──────────────────────────────────────────────────
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")
ROBOFLOW_MODEL_ID = "strawberry_detection_02/2"

# ── AprilTag calibration (from apriltag_localizer.py) ───────────────
TAG_ROBOT_CORNERS = {
    0: (-86.5, 249.0),    # top left
    1: (164.5, 249.0),    # top right
    2: (164.5, 117.0),    # bottom right
    3: (-86.5, 117.0),    # bottom left
}
TAG_OUTER_CORNER_IDX = {
    0: 2,
    1: 3,
    2: 2,
    3: 2,
}

# ── Median smoothing buffer (last 5 valid positions) ─────────────────
_position_buffer = deque(maxlen=5)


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
    cam_pts, rob_pts = [], []
    for det in detections:
        tid = det.tag_id
        if tid not in TAG_ROBOT_CORNERS:
            continue
        cam_pts.append(det.center)
        rob_pts.append(TAG_ROBOT_CORNERS[tid])
    H, _ = cv2.findHomography(
        np.array(cam_pts, dtype=np.float32),
        np.array(rob_pts, dtype=np.float32),
        cv2.RANSAC, 5.0
    )
    return H


def pixel_to_robot(H, px, py):
    pt  = np.array([[[float(px), float(py)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    return float(out[0,0,0]), float(out[0,0,1])


def get_smoothed_position(rx, ry):
    """Add to buffer and return median of last 5 readings."""
    _position_buffer.append((rx, ry))
    xs = [p[0] for p in _position_buffer]
    ys = [p[1] for p in _position_buffer]
    return round(float(np.median(xs)), 2), round(float(np.median(ys)), 2)


def extract_predictions(result):
    """Pull the prediction list out of a Roboflow infer() result."""
    out = result[0] if isinstance(result, list) else result
    return out.get("predictions", [])


# ── ROS2 Node ────────────────────────────────────────────────────────
class StrawberryInferenceNode(Node):
    def __init__(self):
        super().__init__('strawberry_inference_node')
        self.result_pub = self.create_publisher(String, '/strawberry/result', 10)
        self.device = torch.device("cpu")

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

        self.rf_client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=ROBOFLOW_API_KEY
        ).configure(InferenceConfiguration(api_key_transport="header"))

        self.mqtt_client = mqtt.Client()
        self.mqtt_client.on_message = self.on_mqtt_message
        self.mqtt_client.connect("localhost", 1883)
        self.mqtt_client.subscribe("strawberry/detection")
        thread = threading.Thread(target=self.mqtt_client.loop_forever, daemon=True)
        thread.start()
        self.get_logger().info("Strawberry inference node ready.")

    def on_mqtt_message(self, client, userdata, msg):
        try:
            data      = json.loads(msg.payload)
            img_bytes = base64.b64decode(data["image"])
            img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img_bgr   = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

            # ── AprilTag detection + homography ──────────────────────
            detections = detect_tags(img_bgr)
            if len(detections) < 4:
                self.get_logger().warn(
                    f"AprilTags: only {len(detections)}/4 found — skipping frame")
                return

            H = build_homography(detections)

            # ── Roboflow strawberry detection ────────────────────────
            result = self.rf_client.infer(img_bgr, model_id=ROBOFLOW_MODEL_ID)
            preds = extract_predictions(result)
            if not preds:
                self.get_logger().warn("No strawberry detected — skipping frame")
                return

            best = max(preds, key=lambda p: p["confidence"])
            # Roboflow boxes are center-based: x, y = center, width/height = size
            cx, cy = float(best["x"]), float(best["y"])
            bw, bh = float(best["width"]), float(best["height"])

            rx, ry = pixel_to_robot(H, cx, cy)
            robot_x, robot_y = get_smoothed_position(rx, ry)

            # ── Crop (clamped to image bounds) ───────────────────────
            x0 = max(0, int(cx - bw / 2))
            y0 = max(0, int(cy - bh / 2))
            x1 = min(img.width,  int(cx + bw / 2))
            y1 = min(img.height, int(cy + bh / 2))
            img_cropped = img.crop((x0, y0, x1, y1))
            img_cropped.save("/tmp/crop.jpg")
            tensor = self.transform(img_cropped).unsqueeze(0).to(self.device)

            # ── EfficientNet inference ────────────────────────────────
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
                "robot_x_mm": robot_x,
                "robot_y_mm": robot_y,
            })

            ros_msg      = String()
            ros_msg.data = result
            self.result_pub.publish(ros_msg)
            self.get_logger().info(
                f"→ {label} ({confidence}) "
                f"pixel=({cx:.1f},{cy:.1f}) "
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
