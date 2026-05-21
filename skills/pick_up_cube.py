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

    START_CLEARANCE_Z = 0.25
    SAFE_LIFT_ARM_JOINTS = [
        1.445009902188274,
        -1.3882526130365052,
        1.517106999218899,
        0.44638840927472156,
        -0.08897088569736719,
    ]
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
            "The cube may be any color. The skill first moves the arm to the "
            "arm node's lifted joint-space home pose, then opens the gripper, "
            "scans by moving the base/head, aligns to the cube, checks IK, "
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

        self._feedback("Move arm to initial lifted search pose")
        if not self._prepare_arm_for_search():
            return "ARM_INIT_FAILED: Could not move arm to initial lifted search pose", SkillResult.FAILURE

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

    def _safe_open_gripper(self):
        try:
            if not self.manipulation.open_gripper(percent=100.0, duration=0.7, blocking=True):
                self.logger.warning("[PickUpCube] open_gripper returned false; continuing with pose gripper_position")
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] open_gripper failed: {exc}")

    def _prepare_arm_for_search(self) -> bool:
        """Lift into the arm node's joint-space home so wrist hardware is off the floor."""
        try:
            self.manipulation.torque_on()
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] torque_on failed during arm init: {exc}")

        gripper_position = self._current_gripper_position()
        self._lift_current_pose_to_clearance(gripper_position=gripper_position)

        if not self._move_to_lifted_home_pose(gripper_position=gripper_position, duration=3.0):
            self.logger.warning("[PickUpCube] Failed to move to lifted joint home during arm init")
            return False

        self._safe_open_gripper()
        if self._move_to_lifted_home_pose(gripper_position=self.GRIPPER_OPEN, duration=1.0):
            time.sleep(0.4)
            return True

        self.logger.warning("[PickUpCube] Gripper-open lifted home command failed; lifted home pose was reached")
        return True

    def _lift_current_pose_to_clearance(self, gripper_position: float | None) -> bool:
        ee = self.manipulation.get_current_end_effector_pose()
        if ee is None:
            self.logger.warning("[PickUpCube] No current EE pose during arm init; skipping vertical lift")
            return True

        current = ee.get("position", {})
        cur_z = float(current.get("z", 0.0))
        if cur_z >= self.START_CLEARANCE_Z:
            return True

        rpy = self.manipulation.get_current_orientation_rpy() or {}
        success = self.manipulation.move_to_cartesian_pose(
            x=float(current.get("x", 0.12)),
            y=float(current.get("y", 0.0)),
            z=self.START_CLEARANCE_Z,
            roll=float(rpy.get("roll", self.ROLL)),
            pitch=float(rpy.get("pitch", self.PITCH_DOWN)),
            yaw=float(rpy.get("yaw", self.YAW_CENTER)),
            duration=1.8,
            blocking=True,
            gripper_position=gripper_position,
        )
        if not success:
            self.logger.warning("[PickUpCube] Failed to lift current pose to clearance during arm init")
        return success

    def _move_to_lifted_home_pose(self, gripper_position: float | None, duration: float) -> bool:
        gripper = self.GRIPPER_OPEN if gripper_position is None else float(gripper_position)
        return self.manipulation.move_to_joint_positions(
            joint_positions=[*self.SAFE_LIFT_ARM_JOINTS, gripper],
            duration=duration,
            blocking=True,
        )

    def _current_gripper_position(self) -> float | None:
        try:
            self.manipulation.spin_node_to_refresh_topics(count=10, timeout_sec=0.01)
        except Exception:
            pass

        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None or not getattr(arm_state, "position", None) or len(arm_state.position) < 6:
            return None
        return float(arm_state.position[5])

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
