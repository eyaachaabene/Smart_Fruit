#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Pose
from my_robot_interfaces.msg import RobotCommand
import json, time, threading

# Fixed Z height for picking up a strawberry off the tray (table plane).
# X/Y for pickup now come from the AprilTag-computed position instead.
PICKUP_Z = -0.03099999949336052

# Ready/home position (no longer used: the return move now sends "home" on /stm32_cmd)
READY_POS  = {"x": 0.0, "y": 0.0, "z": 0.0}

BIN_FRESH  = {"x":  0.369, "y":  0.021, "z": 0.097}
BIN_ROTTEN = {"x": -0.366, "y":  0.140, "z": 0.110}

# Safety bounds (meters) — reject wildly out-of-range positions rather than
# sending the arm somewhere unsafe if AprilTag detection glitches.
X_MIN, X_MAX = -0.40, 0.40
Y_MIN, Y_MAX = -0.10, 0.40


class StrawberrySorterNode(Node):
    def __init__(self):
        super().__init__('strawberry_sorter_node')

        self.cmd_pub = self.create_publisher(RobotCommand, '/robot_cmd', 10)
        self.stm32_pub = self.create_publisher(String, '/stm32_cmd', 10)

        self.create_subscription(String, '/strawberry/result', self.result_callback, 10)

        self.busy = False
        self.last_sort_time = 0
        self.get_logger().info("Strawberry sorter node ready.")

    def send_pose(self, pos, gripper_open=True):
        msg = RobotCommand()
        msg.base_id = "strawberry_sorter"
        msg.target_pose.position.x = pos["x"]
        msg.target_pose.position.y = pos["y"]
        msg.target_pose.position.z = pos["z"]
        msg.target_pose.orientation.x = 1.0
        msg.target_pose.orientation.y = 0.0
        msg.target_pose.orientation.z = 0.0
        msg.target_pose.orientation.w = 0.0
        msg.gripper_state = gripper_open
        self.cmd_pub.publish(msg)

    def send_gripper(self, open_gripper):
        msg = String()
        msg.data = "grip_open" if open_gripper else "grip_close"
        self.stm32_pub.publish(msg)

    def send_home(self):
        msg = String()
        msg.data = "home"          # use "reset" for the full StallGuard homing
        self.stm32_pub.publish(msg)

    def sort_sequence(self, label, pickup_pos):
        self.get_logger().info(
            f"Starting sort sequence: {label} at pickup=({pickup_pos['x']:.4f}, "
            f"{pickup_pos['y']:.4f}, {pickup_pos['z']:.4f})")

        # 1. Move to the ACTUAL detected strawberry position
        self.get_logger().info("Moving to detected strawberry position...")
        self.send_pose(pickup_pos, gripper_open=True)
        time.sleep(4.0)

        # 2. Close gripper to grab
        self.get_logger().info("Gripping strawberry...")
        self.send_gripper(open_gripper=False)
        time.sleep(2.0)

        # 3. Move to correct bin
        bin_pos = BIN_FRESH if label == "fresh" else BIN_ROTTEN
        self.get_logger().info(f"Moving to {'fresh' if label == 'fresh' else 'rotten'} bin...")
        self.send_pose(bin_pos, gripper_open=False)
        time.sleep(4.0)

        # 4. Open gripper to drop
        self.get_logger().info("Dropping strawberry...")
        self.send_gripper(open_gripper=True)
        time.sleep(2.0)

        # 5. Return to home via the STM32 command (no pose, no float/int issue)
        self.get_logger().info("Returning to home position...")
        self.send_home()
        time.sleep(3.0)

        self.get_logger().info("Sort sequence complete.")
        self.last_sort_time = time.time()
        self.busy = False

    def result_callback(self, msg):
        if self.busy:
            return
        if time.time() - self.last_sort_time < 5.0:
            return

        data = json.loads(msg.data)
        label = data["label"]
        confidence = data["confidence"]

        self.get_logger().info(f"Received: {label} (conf={confidence})")

        if confidence < 0.5:
            self.get_logger().info(f"Confidence too low ({confidence}), skipping.")
            return

        # AprilTag-computed position arrives in millimeters, in the robot's
        # calibrated frame (see apriltag_localizer.py / TAG_ROBOT_CORNERS).
        # Convert to meters to match MoveIt's units.
        if "robot_x_mm" not in data or "robot_y_mm" not in data:
            self.get_logger().error("Missing robot_x_mm/robot_y_mm in result — skipping.")
            return

        x_m = data["robot_x_mm"] / 1000.0
        y_m = data["robot_y_mm"] / 1000.0

        if not (X_MIN <= x_m <= X_MAX and Y_MIN <= y_m <= Y_MAX):
            self.get_logger().warn(
                f"Computed position out of safe bounds (x={x_m:.3f}, y={y_m:.3f}) — skipping.")
            return

        pickup_pos = {"x": x_m, "y": y_m, "z": PICKUP_Z}

        self.busy = True
        thread = threading.Thread(
            target=self.sort_sequence, args=(label, pickup_pos), daemon=True)
        thread.start()


def main(args=None):
    rclpy.init(args=args)
    node = StrawberrySorterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == '__main__':
    main()
