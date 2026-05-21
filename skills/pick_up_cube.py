#!/usr/bin/env python3
"""
Pick up a small cube from the floor.

The skill scans with the head camera, aligns the base until the cube is in
front of the arm, estimates a reachable grasp pose, performs an IK-checked
top-down grasp, then verifies the grasp using wrist vision and gripper state.
"""

import math
import time

from brain_client.skill_types import Interface, InterfaceType, RobotState, RobotStateType, Skill, SkillResult
from skills._cube_vision import VisionDetection, annotate_detection, detect_cube


class PickUpCube(Skill):
    """Pick up one cube from the floor using camera search, base alignment, IK, and gripper verification."""

    manipulation = Interface(InterfaceType.MANIPULATION)
    mobility = Interface(InterfaceType.MOBILITY)
    head = Interface(InterfaceType.HEAD)
    main_image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)
    wrist_image = RobotState(RobotStateType.LAST_WRIST_CAMERA_IMAGE_B64)

    HEAD_FLOOR_DEG = -25
    ROLL = 0.0
    PITCH_DOWN = 1.45
    YAW_CENTER = 0.0

    GRIPPER_OPEN = 0.85
    DEFAULT_CLOSE_STRENGTH = 0.24

    SAFE_INITIAL_ARM_JOINTS = [1.4, 0.0, 0.0, 0.0, 0.0]
    MIN_SAFE_DISTAL_HEIGHT_M = 0.12
    SAFE_INITIAL_JOINT_TOLERANCE_RAD = 0.18
    SAFE_INITIAL_VERIFY_TIMEOUT_S = 5.0
    PRE_GRASP_Z = 0.125
    LIFT_Z = 0.155
    MIN_GRASP_Z = 0.023
    MAX_GRASP_Z = 0.055

    ROTATE_GAIN_RAD = 0.95
    MAX_ROTATE_STEP_RAD = 0.32
    CENTER_TOLERANCE = 0.08
    NEAR_SIZE = 0.105
    NEAR_Y = 0.66
    SEARCH_ROTATION_RAD = math.radians(28.0)

    def __init__(self, logger):
        super().__init__(logger)
        self._cancelled = False

    @property
    def name(self):
        return "pick_up_cube"

    def guidelines(self):
        return (
            "Use to find and pick up one cube or cube-shaped block from the floor. "
            "The cube may be any color. The skill first moves the arm to a "
            "verified high joint-space initial pose, then opens the gripper, "
            "verifies the distal arm hardware is off the floor, scans by "
            "moving the base/head, aligns to the cube, checks IK, "
            "grasps, lifts, and returns failure only "
            "when the cube cannot be found, IK is unreachable, motion fails, or the "
            "post-grasp check clearly shows an empty gripper. Retry parameters: "
            "forward_offset_m shifts the grasp forward/back, lateral_offset_m shifts "
            "left/right, grasp_z_offset_m changes descent height, close_strength "
            "changes gripper closure, max_scan_steps controls search effort."
        )

    def guidelines_when_running(self):
        return (
            "If the skill reports CUBE_NOT_FOUND, retry with a larger max_scan_steps. "
            "If it reports IK_FAILED, retry with a small forward_offset_m such as -0.03 "
            "or lateral_offset_m +/-0.03. If it reports GRASP_EMPTY, retry with "
            "grasp_z_offset_m=-0.005 and/or close_strength=0.30."
        )

    def execute(
        self,
        forward_offset_m: float = 0.0,
        lateral_offset_m: float = 0.0,
        grasp_z_offset_m: float = 0.0,
        close_strength: float = DEFAULT_CLOSE_STRENGTH,
        cube_size_m: float = 0.04,
        max_scan_steps: int = 12,
        strict_verification: bool = False,
    ):
        """Find and pick up a floor cube.

        Args:
            forward_offset_m: Retry adjustment in meters; positive grasps farther forward.
            lateral_offset_m: Retry adjustment in meters; positive shifts left in base_link.
            grasp_z_offset_m: Retry adjustment in meters; negative descends lower.
            close_strength: Extra closing radians beyond neutral closed position.
            cube_size_m: Approximate cube side length, used for grasp height.
            max_scan_steps: Number of rotate-and-detect attempts before giving up.
            strict_verification: If True, uncertain grasp verification is treated as failure.
        """
        self._cancelled = False
        close_strength = max(0.05, min(0.45, float(close_strength)))

        if not self._interfaces_ready():
            return "Required robot interfaces are not available", SkillResult.FAILURE

        self._feedback("Move gripper to safe lifted initial pose")
        safe_initial, safe_detail = self.move_to_safe_initial_pose()
        if not safe_initial:
            return f"ARM_INIT_FAILED_UNSAFE_GRIPPER_HEIGHT: {safe_detail}", SkillResult.FAILURE

        self._feedback("Tilt head down to look for cube")
        self.head.set_position(self.HEAD_FLOOR_DEG)
        time.sleep(0.8)

        self._feedback("Detect cube")
        detection = self._find_and_align_cube(max_scan_steps=max(1, int(max_scan_steps)))
        if self._cancelled:
            return "Pick up cube cancelled", SkillResult.CANCELLED
        if detection is None:
            return "CUBE_NOT_FOUND: No cube detected", SkillResult.FAILURE

        annotated = annotate_detection(self.main_image, detection)
        self._feedback(f"Cube detected: {detection.as_dict()}", annotated)

        self._feedback("Estimate cube position")
        x, y, grasp_z = self._estimate_grasp_pose(
            detection=detection,
            cube_size_m=cube_size_m,
            forward_offset_m=forward_offset_m,
            lateral_offset_m=lateral_offset_m,
            grasp_z_offset_m=grasp_z_offset_m,
        )
        self.logger.info(f"[PickUpCube] estimated pose x={x:.3f}, y={y:.3f}, z={grasp_z:.3f}")

        self._feedback("Check IK")
        if not self._pose_is_reachable(x, y, self.PRE_GRASP_Z) or not self._pose_is_reachable(x, y, grasp_z):
            return f"IK_FAILED: Estimated cube pose is unreachable x={x:.3f}, y={y:.3f}, z={grasp_z:.3f}", SkillResult.FAILURE

        self._feedback("Move to pre-grasp pose")
        if not self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=self.PRE_GRASP_Z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=2.0,
            blocking=True,
            gripper_position=self.GRIPPER_OPEN,
        ):
            return "MOVE_FAILED: Could not move to pre-grasp pose", SkillResult.FAILURE

        self._feedback("Descend")
        if not self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=grasp_z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=1.2,
            blocking=True,
            gripper_position=self.GRIPPER_OPEN,
        ):
            return "MOVE_FAILED: Descent failed", SkillResult.FAILURE

        self._feedback("Close gripper")
        closed = self.manipulation.close_gripper(strength=close_strength, duration=0.8, blocking=True)
        if not closed:
            closed = self.manipulation.move_to_cartesian_pose(
                x=x,
                y=y,
                z=grasp_z,
                roll=self.ROLL,
                pitch=self.PITCH_DOWN,
                yaw=self.YAW_CENTER,
                duration=0.8,
                blocking=True,
                gripper_position=-abs(close_strength),
            )
        if not closed:
            return "GRIPPER_FAILED: Gripper close failed", SkillResult.FAILURE
        time.sleep(0.4)

        self._feedback("Lift")
        if not self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=self.LIFT_Z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=1.3,
            blocking=True,
            gripper_position=-abs(close_strength),
        ):
            return "MOVE_FAILED: Lift failed", SkillResult.FAILURE

        self._feedback("Verify grasp")
        verified, clear_empty, detail = self._verify_grasp(close_strength=close_strength)
        if verified:
            return f"GRASP_SUCCESS: Cube grasped ({detail})", SkillResult.SUCCESS
        if clear_empty:
            return f"GRASP_EMPTY: Cube was not grasped ({detail})", SkillResult.FAILURE
        if strict_verification:
            return f"GRASP_UNCERTAIN: Could not verify grasp ({detail})", SkillResult.FAILURE
        return f"GRASP_SUCCESS_UNCERTAIN: Grasp motion completed, but verification is uncertain ({detail})", SkillResult.SUCCESS

    def cancel(self):
        self._cancelled = True
        self._stop_base()
        return "Pick up cube cancelled"

    def _interfaces_ready(self) -> bool:
        return self.manipulation is not None and self.mobility is not None and self.head is not None

    def _feedback(self, message: str, image_b64: str | None = None):
        self.logger.info(f"[PickUpCube] {message}")
        self._send_feedback(message, image_b64)

    def _find_and_align_cube(self, max_scan_steps: int) -> VisionDetection | None:
        detection = None
        scans = 0
        align_steps = 0

        while scans < max_scan_steps and not self._cancelled:
            detection = detect_cube(self.main_image)
            if detection is None or detection.confidence < 0.35:
                self._feedback(f"Detect cube: scan direction {scans + 1}/{max_scan_steps}")
                if not self.mobility.rotate(self.SEARCH_ROTATION_RAD):
                    self.logger.warning("[PickUpCube] rotate search failed; trying velocity spin")
                    self._turn_base(angular_z=0.35, duration=0.7)
                scans += 1
                time.sleep(0.35)
                continue

            centered = abs(detection.x_error) <= self.CENTER_TOLERANCE
            close_enough = max(detection.width, detection.height) >= self.NEAR_SIZE or detection.y_center >= self.NEAR_Y
            if centered and close_enough:
                return detection

            if not centered:
                angle = -max(-self.MAX_ROTATE_STEP_RAD, min(self.MAX_ROTATE_STEP_RAD, detection.x_error * self.ROTATE_GAIN_RAD))
                self._feedback(f"Align base to cube: x_error={detection.x_error:.2f}, rotate={angle:.2f}rad")
                if not self.mobility.rotate(angle):
                    self._turn_base(angular_z=0.35 if angle > 0 else -0.35, duration=min(0.8, abs(angle) / 0.35 + 0.15))
                time.sleep(0.35)
            elif not close_enough:
                self._feedback("Move closer to cube")
                self._drive_forward(duration=0.55, speed=0.08)
                time.sleep(0.35)

            align_steps += 1
            if align_steps >= max_scan_steps:
                break

        return detection

    def _estimate_grasp_pose(
        self,
        detection: VisionDetection,
        cube_size_m: float,
        forward_offset_m: float,
        lateral_offset_m: float,
        grasp_z_offset_m: float,
    ) -> tuple[float, float, float]:
        apparent_size = max(detection.width, detection.height)
        x_from_size = 0.32 - max(0.0, apparent_size - 0.055) * 0.85
        x_from_y = 0.34 - max(0.0, detection.y_center - 0.43) * 0.32
        x = 0.55 * x_from_size + 0.45 * x_from_y + forward_offset_m
        x = max(0.17, min(0.35, x))

        y = (0.5 - detection.x_center) * 0.22 + lateral_offset_m
        y = max(-0.13, min(0.13, y))

        cube_size_m = max(0.025, min(0.07, cube_size_m))
        grasp_z = cube_size_m * 0.55 + 0.004 + grasp_z_offset_m
        grasp_z = max(self.MIN_GRASP_Z, min(self.MAX_GRASP_Z, grasp_z))
        return x, y, grasp_z

    def _pose_is_reachable(self, x: float, y: float, z: float) -> bool:
        joints = self.manipulation.solve_ik(
            x=x,
            y=y,
            z=z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            timeout=1.5,
        )
        return bool(joints)

    def _verify_grasp(self, close_strength: float) -> tuple[bool, bool, str]:
        time.sleep(0.5)
        wrist_detection = detect_cube(self.wrist_image)
        contact, empty, gripper_detail = self._gripper_contact_state(close_strength=close_strength)

        if wrist_detection is not None and wrist_detection.confidence >= 0.35 and wrist_detection.area >= 0.015:
            return True, False, f"wrist_camera_cube={wrist_detection.as_dict()}; {gripper_detail}"
        if contact:
            return True, False, gripper_detail
        if empty and wrist_detection is None:
            return False, True, gripper_detail
        if wrist_detection is not None and wrist_detection.confidence < 0.25 and empty:
            return False, True, f"weak_wrist_detection={wrist_detection.as_dict()}; {gripper_detail}"
        return False, False, f"wrist_detection={wrist_detection.as_dict() if wrist_detection else None}; {gripper_detail}"

    def _gripper_contact_state(self, close_strength: float) -> tuple[bool, bool, str]:
        try:
            self.manipulation.spin_node_to_refresh_topics(count=10, timeout_sec=0.01)
        except Exception:
            pass

        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None:
            return False, False, "no_arm_state"

        position = None
        effort = None
        if getattr(arm_state, "position", None) and len(arm_state.position) >= 6:
            position = float(arm_state.position[5])
        if getattr(arm_state, "effort", None) and len(arm_state.effort) >= 6:
            effort = abs(float(arm_state.effort[5]))

        target_closed = -abs(close_strength)
        contact_by_position = position is not None and position > target_closed + 0.065
        empty_by_position = position is not None and position <= target_closed + 0.035
        contact_by_effort = effort is not None and effort >= 8.0
        detail = f"gripper_position={position}, gripper_effort={effort}, target={target_closed:.3f}"
        return contact_by_position or contact_by_effort, empty_by_position and not contact_by_effort, detail

    def move_to_safe_initial_pose(self) -> tuple[bool, str]:
        """Move to a verified lifted search pose before any vision or planning."""
        self._stop_base()
        try:
            self.manipulation.torque_on()
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] torque_on failed during arm init: {exc}")

        current = self._current_joint_positions()
        if current is None:
            return False, "no_arm_state"

        # Lift shoulder/elbow/wrist first while preserving joint1. This avoids
        # sweeping the gripper sideways while it may still be near the floor.
        current_gripper = current[5]
        lift_target = [current[0], 0.0, 0.0, 0.0, 0.0, current_gripper]
        if not self._send_joint_target(lift_target, duration=3.0):
            return False, "failed_to_send_vertical_lift_joint_target"

        lifted, lift_detail = self._wait_until_safe_initial_pose(
            target_arm_joints=lift_target[:5],
            timeout_s=self.SAFE_INITIAL_VERIFY_TIMEOUT_S,
        )
        if not lifted:
            return False, f"vertical_lift_not_safe; {lift_detail}"

        search_target = [*self.SAFE_INITIAL_ARM_JOINTS, current_gripper]
        if not self._send_joint_target(search_target, duration=2.0):
            return False, "failed_to_send_safe_search_joint_target"

        positioned, position_detail = self._wait_until_safe_initial_pose(
            target_arm_joints=search_target[:5],
            timeout_s=self.SAFE_INITIAL_VERIFY_TIMEOUT_S,
        )
        if not positioned:
            return False, f"safe_search_pose_not_reached; {position_detail}"

        open_target = [*self.SAFE_INITIAL_ARM_JOINTS, self.GRIPPER_OPEN]
        if not self._send_joint_target(open_target, duration=1.0):
            return False, "failed_to_send_safe_gripper_open_target"

        opened_safe, opened_detail = self._wait_until_safe_initial_pose(
            target_arm_joints=open_target[:5],
            timeout_s=2.0,
        )
        if not opened_safe:
            return False, f"safe_pose_lost_after_gripper_open; {opened_detail}"

        held_safe, held_detail = self._hold_safe_initial_pose(
            target_arm_joints=open_target[:5],
            duration_s=1.0,
        )
        if not held_safe:
            return False, f"safe_pose_lost_while_opening_gripper; {held_detail}"
        return True, held_detail

    def _send_joint_target(self, joint_positions: list[float], duration: float) -> bool:
        return self.manipulation.move_to_joint_positions(
            joint_positions=joint_positions,
            duration=duration,
            blocking=False,
        )

    def _wait_until_safe_initial_pose(self, target_arm_joints: list[float], timeout_s: float) -> tuple[bool, str]:
        deadline = time.time() + timeout_s
        last_detail = "not_checked"
        while time.time() < deadline and not self._cancelled:
            safe, detail = self._verify_safe_initial_pose(target_arm_joints=target_arm_joints)
            if safe:
                return True, detail
            last_detail = detail
            time.sleep(0.1)
        return False, last_detail

    def _hold_safe_initial_pose(self, target_arm_joints: list[float], duration_s: float) -> tuple[bool, str]:
        deadline = time.time() + duration_s
        detail = "not_checked"
        while time.time() < deadline and not self._cancelled:
            safe, detail = self._verify_safe_initial_pose(target_arm_joints=target_arm_joints)
            if not safe:
                return False, detail
            time.sleep(0.1)
        return True, detail

    def _verify_safe_initial_pose(self, target_arm_joints: list[float]) -> tuple[bool, str]:
        joints = self._current_joint_positions()
        if joints is None:
            return False, "no_arm_state"

        arm_errors = [abs(joints[i] - target_arm_joints[i]) for i in range(5)]
        max_error = max(arm_errors)
        if max_error > self.SAFE_INITIAL_JOINT_TOLERANCE_RAD:
            return (
                False,
                f"joint_target_not_reached max_arm_error={max_error:.3f} "
                f"current_arm_joints={[round(v, 3) for v in joints[:5]]}",
            )

        heights = self._distal_component_heights(joints)
        unsafe = {name: height for name, height in heights.items() if height < self.MIN_SAFE_DISTAL_HEIGHT_M}
        if unsafe:
            return (
                False,
                f"unsafe_distal_heights min_required={self.MIN_SAFE_DISTAL_HEIGHT_M:.3f} "
                f"heights={self._format_heights(heights)}",
            )

        return True, f"safe_distal_heights={self._format_heights(heights)}"

    def _current_joint_positions(self) -> list[float] | None:
        try:
            self.manipulation.spin_node_to_refresh_topics(count=10, timeout_sec=0.01)
        except Exception:
            pass

        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None or not getattr(arm_state, "position", None):
            return None

        positions = list(arm_state.position)
        names = list(getattr(arm_state, "name", []) or [])
        joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        if names and all(name in names for name in joint_names):
            return [float(positions[names.index(name)]) for name in joint_names]
        if len(positions) >= 6:
            return [float(value) for value in positions[:6]]
        return None

    def _distal_component_heights(self, joints: list[float]) -> dict[str, float]:
        frames = self._fk_frames(joints)
        return {
            "joint5_origin": frames["link5"][2][3],
            "joint6_left_origin": frames["link61"][2][3],
            "joint6_right_origin": frames["link62"][2][3],
            "wrist_camera_origin": frames["arm_camera_link"][2][3],
            "ee_origin": frames["ee_link"][2][3],
            "link5_collision_min": self._box_min_z(frames["link5"], (0.027, 0.0, 0.031), (0.054, 0.044, 0.093)),
            "left_gripper_collision_min": self._box_min_z(frames["link61"], (0.024, 0.0, 0.0), (0.048, 0.016, 0.0389)),
            "right_gripper_collision_min": self._box_min_z(frames["link62"], (0.024, 0.0, 0.0), (0.048, 0.016, 0.0389)),
        }

    def _fk_frames(self, joints: list[float]) -> dict[str, list[list[float]]]:
        q1, q2, q3, q4, q5, q6 = joints[:6]
        transform = self._identity_matrix()
        transform = self._matmul(transform, self._translation(0.086, -0.05285, 0.04025))
        transform = self._matmul(transform, self._rotation((0.0, 0.0, 1.0), q1))

        transform = self._matmul(transform, self._translation(0.0, 0.0, 0.04425))
        transform = self._matmul(transform, self._rotation((0.0, 1.0, 0.0), q2))

        transform = self._matmul(transform, self._translation(0.02825, 0.0, 0.12125))
        transform = self._matmul(transform, self._rotation((0.0, 1.0, 0.0), q3))

        transform = self._matmul(transform, self._translation(0.1375, 0.0, 0.0045))
        transform = self._matmul(transform, self._rotation((0.0, 1.0, 0.0), q4))

        link5 = self._matmul(transform, self._translation(0.019, 0.0, 0.0))
        link5 = self._matmul(link5, self._rotation((1.0, 0.0, 0.0), q5))
        link61 = self._matmul(link5, self._translation(0.044, -0.0092, 0.0))
        link61 = self._matmul(link61, self._rotation((0.0, 0.0, -1.0), q6))
        link62 = self._matmul(link5, self._translation(0.044, 0.0091, 0.0))
        link62 = self._matmul(link62, self._rotation((0.0, 0.0, -1.0), -q6))
        return {
            "link5": link5,
            "link61": link61,
            "link62": link62,
            "ee_link": self._matmul(link5, self._translation(0.091838, 0.0, 0.0)),
            "arm_camera_link": self._matmul(link5, self._translation(0.03378, 0.0, 0.05052)),
        }

    def _box_min_z(self, transform: list[list[float]], center: tuple[float, float, float], size: tuple[float, float, float]) -> float:
        min_z = float("inf")
        for dx in (-size[0] / 2.0, size[0] / 2.0):
            for dy in (-size[1] / 2.0, size[1] / 2.0):
                for dz in (-size[2] / 2.0, size[2] / 2.0):
                    point = (center[0] + dx, center[1] + dy, center[2] + dz)
                    min_z = min(min_z, self._transform_point(transform, point)[2])
        return min_z

    def _format_heights(self, heights: dict[str, float]) -> dict[str, float]:
        return {name: round(height, 3) for name, height in heights.items()}

    def _identity_matrix(self) -> list[list[float]]:
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    def _translation(self, x: float, y: float, z: float) -> list[list[float]]:
        matrix = self._identity_matrix()
        matrix[0][3] = x
        matrix[1][3] = y
        matrix[2][3] = z
        return matrix

    def _rotation(self, axis: tuple[float, float, float], angle: float) -> list[list[float]]:
        x, y, z = axis
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        one_minus_cos = 1.0 - cos_a
        return [
            [
                cos_a + x * x * one_minus_cos,
                x * y * one_minus_cos - z * sin_a,
                x * z * one_minus_cos + y * sin_a,
                0.0,
            ],
            [
                y * x * one_minus_cos + z * sin_a,
                cos_a + y * y * one_minus_cos,
                y * z * one_minus_cos - x * sin_a,
                0.0,
            ],
            [
                z * x * one_minus_cos - y * sin_a,
                z * y * one_minus_cos + x * sin_a,
                cos_a + z * z * one_minus_cos,
                0.0,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]

    def _matmul(self, left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
        result = [[0.0 for _ in range(4)] for _ in range(4)]
        for row in range(4):
            for col in range(4):
                result[row][col] = sum(left[row][idx] * right[idx][col] for idx in range(4))
        return result

    def _transform_point(self, transform: list[list[float]], point: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = point
        return (
            transform[0][0] * x + transform[0][1] * y + transform[0][2] * z + transform[0][3],
            transform[1][0] * x + transform[1][1] * y + transform[1][2] * z + transform[1][3],
            transform[2][0] * x + transform[2][1] * y + transform[2][2] * z + transform[2][3],
        )

    def _drive_forward(self, duration: float, speed: float):
        self.mobility.send_cmd_vel(linear_x=speed, angular_z=0.0)
        time.sleep(duration)
        self._stop_base()

    def _turn_base(self, angular_z: float, duration: float):
        self.mobility.send_cmd_vel(linear_x=0.0, angular_z=angular_z)
        time.sleep(duration)
        self._stop_base()

    def _stop_base(self):
        try:
            self.mobility.send_cmd_vel(linear_x=0.0, angular_z=0.0)
        except Exception:
            pass
