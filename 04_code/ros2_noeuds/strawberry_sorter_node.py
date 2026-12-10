#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from geometry_msgs.msg import Pose
from my_robot_interfaces.msg import RobotCommand
import json, time, threading

STRAWBERRY_POS = {"x": -0.00800000037997961, "y": 0.14000000059604645, "z": -0.03099999949336052}
PICK_Z         = STRAWBERRY_POS["z"]  # fixed table height for picking (m)
MAX_REACH      = 0.45                 # m from the base; farther targets are skipped

# Joint poses: joint_basis_arm1, joint_arm1_arm2, joint_arm2_arm3, joint_arm3_greifer
ARM_JOINT_NAMES = [
    "joint_basis_arm1",
    "joint_arm1_arm2",
    "joint_arm2_arm3",
    "joint_arm3_greifer",
]
# Same as INITIAL_JOINT_POSITION in strawberry_inference_node (camera view)
READY_JOINTS      = [-3.0832678711704635, -0.26179381119430334, -0.41887009791088536, -0.6282722513089005]
BIN_FRESH_JOINTS  = [-1.5710919088766693, -0.8377401958217707, -1.727839153882402, -4.18848167539267]
BIN_ROTTEN_JOINTS = [-4.477611940298507,  -0.8377401958217707, -1.727839153882402, -4.18848167539267]
HOME_JOINTS       = [0.0, 0.0, 0.0, 0.0]  # STM32 "home" = all motors at step 0

# Same safety clamp as stm32_serial_node; targets outside it can never be reached.
JOINT_LIMITS = {
    "joint_basis_arm1":   (-6.17, 0.0),
    "joint_arm1_arm2":    (-2.04, 0.0),
    "joint_arm2_arm3":    (-2.42, 0.0),
    "joint_arm3_greifer": (-1.57, 1.57),
}

JOINT_TOLERANCE = 0.05  # rad; a move counts as finished when every arm joint is this close

class StrawberrySorterNode(Node):
    def __init__(self):
        super().__init__('strawberry_sorter_node')

        self.cmd_pub = self.create_publisher(RobotCommand, '/robot_cmd', 10)
        self.stm32_pub = self.create_publisher(String, '/stm32_cmd', 10)
        self.trajectory_pub = self.create_publisher(JointTrajectory, '/planned_trajectory', 10)

        self.create_subscription(String, '/strawberry/result', self.result_callback, 10)
        self.joint_positions = {}
        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)

        # Trajectory that MoveIt planned for our last send_pose()
        self.moveit_trajectory = None
        self.moveit_trajectory_event = threading.Event()
        self.create_subscription(
            JointTrajectory, '/planned_trajectory', self.trajectory_callback, 10)

        self.busy = False
        self.last_sort_time = 0
        self.get_logger().info("Strawberry sorter node ready.")

    def joint_state_callback(self, msg):
        self.joint_positions.update(zip(msg.name, msg.position))

    def trajectory_callback(self, msg):
        # Our own send_joints() also publishes here; only keep the first
        # trajectory after a send_pose(), which is MoveIt's plan.
        if not self.moveit_trajectory_event.is_set():
            self.moveit_trajectory = msg
            self.moveit_trajectory_event.set()

    def wait_for_joints(self, names, targets, timeout):
        """Block until the arm is at the target joints. Returns False on timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if all(abs(self.joint_positions.get(n, float("inf")) - t) <= JOINT_TOLERANCE
                   for n, t in zip(names, targets)):
                return True
            time.sleep(0.05)
        self.get_logger().warn("Timed out waiting for the arm to reach its target.")
        return False

    def move_joints(self, joints, duration_sec=4):
        clamped = [max(JOINT_LIMITS[n][0], min(JOINT_LIMITS[n][1], j))
                   for n, j in zip(ARM_JOINT_NAMES, joints)]
        for n, j, c in zip(ARM_JOINT_NAMES, joints, clamped):
            if j != c:
                self.get_logger().warn(
                    f"{n} target {j:.3f} rad is outside its limits, robot will stop at {c:.3f}.")
        joints = clamped
        self.send_joints(joints, duration_sec)
        return self.wait_for_joints(ARM_JOINT_NAMES, joints, timeout=duration_sec + 10.0)

    def move_home(self):
        self.send_home()
        return self.wait_for_joints(ARM_JOINT_NAMES, HOME_JOINTS, timeout=30.0)

    def move_pose(self, pos, gripper_open=True):
        """Send a Cartesian target through MoveIt and wait until the arm got there."""
        self.moveit_trajectory = None
        self.moveit_trajectory_event.clear()
        self.send_pose(pos, gripper_open)
        if not self.moveit_trajectory_event.wait(timeout=15.0):
            self.get_logger().error("MoveIt did not return a trajectory (planning failed?).")
            return False
        traj = self.moveit_trajectory
        end = traj.points[-1]
        duration = end.time_from_start.sec + end.time_from_start.nanosec * 1e-9
        return self.wait_for_joints(traj.joint_names, end.positions, timeout=duration + 10.0)

    def send_joints(self, joints, duration_sec=4):
        trajectory = JointTrajectory()
        trajectory.joint_names = ARM_JOINT_NAMES

        target = JointTrajectoryPoint()
        target.positions = joints
        target.time_from_start.sec = duration_sec

        if all(name in self.joint_positions for name in ARM_JOINT_NAMES):
            start = JointTrajectoryPoint()
            start.positions = [self.joint_positions[name] for name in ARM_JOINT_NAMES]
            start.time_from_start.sec = 0
            trajectory.points = [start, target]
        else:
            self.get_logger().warn("No /joint_states yet, sending target only.")
            trajectory.points = [target]
        self.trajectory_pub.publish(trajectory)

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
        msg.data = "home"
        self.stm32_pub.publish(msg)

    def sort_sequence(self, label, pick_pos):
        try:
            self.get_logger().info(f"Starting sort sequence: {label}")

            # 1. Home
            self.get_logger().info("Going home...")
            self.move_home()

            # 2. Ready position
            self.get_logger().info("Moving to ready position...")
            self.move_joints(READY_JOINTS)

            # 3. Strawberry position, grab
            self.get_logger().info(
                f"Moving to strawberry at x={pick_pos['x']:.3f}, y={pick_pos['y']:.3f}, "
                f"z={pick_pos['z']:.3f} m...")
            if not self.move_pose(pick_pos, gripper_open=True):
                self.get_logger().error("Could not reach the strawberry, aborting.")
                self.move_home()
                return
            self.send_gripper(open_gripper=False)
            time.sleep(2.0)

            # 4. Fresh or rotten bin, release
            bin_joints = BIN_FRESH_JOINTS if label == "fresh" else BIN_ROTTEN_JOINTS
            self.get_logger().info(f"Moving to {label} bin...")
            self.move_joints(bin_joints)
            self.send_gripper(open_gripper=True)
            time.sleep(2.0)

            # 5. Home
            self.get_logger().info("Going home...")
            self.move_home()

            self.get_logger().info("Sort sequence complete.")
        finally:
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

        if confidence < 0.6:
            self.get_logger().info(f"Confidence too low ({confidence}), skipping.")
            return

        # Strawberry position from the inference node (mm, robot frame)
        pick_pos = {
            "x": data["robot_x_mm"] / 1000.0,
            "y": data["robot_y_mm"] / 1000.0,
            "z": PICK_Z,
        }
        if (pick_pos["x"] ** 2 + pick_pos["y"] ** 2) ** 0.5 > MAX_REACH:
            self.get_logger().warn(
                f"Strawberry at ({pick_pos['x']:.3f}, {pick_pos['y']:.3f}) m is out of reach, skipping.")
            return

        self.busy = True
        thread = threading.Thread(target=self.sort_sequence, args=(label, pick_pos), daemon=True)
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
