#!/usr/bin/env python3
"""
Drop a held cube into a basket.

The basket is expected to be in a fixed task area, but this skill still uses
camera search and base alignment so small setup changes do not break the drop.
"""

import math
import time

from brain_client.skill_types import Interface, InterfaceType, RobotState, RobotStateType, Skill, SkillResult
from skills._cube_vision import VisionDetection, annotate_detection, detect_basket, detect_cube


class DropCubeInBasket(Skill):
    """Find a basket and release the currently held cube into it."""

    manipulation = Interface(InterfaceType.MANIPULATION)
    mobility = Interface(InterfaceType.MOBILITY)
    head = Interface(InterfaceType.HEAD)
    main_image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)
    wrist_image = RobotState(RobotStateType.LAST_WRIST_CAMERA_IMAGE_B64)

    HEAD_FLOOR_DEG = -22
    ROLL = 0.0
    PITCH_DOWN = 1.45
    YAW_CENTER = 0.0

    GRIPPER_OPEN_PERCENT = 100.0
    GRIPPER_OPEN_POSITION = 0.85

    SEARCH_ROTATION_RAD = math.radians(30.0)
    ROTATE_GAIN_RAD = 0.90
    MAX_ROTATE_STEP_RAD = 0.32
    CENTER_TOLERANCE = 0.10
    NEAR_SIZE = 0.17
    NEAR_Y = 0.60

    SAFE_Z = 0.22
    MIN_RELEASE_Z = 0.105
    MAX_RELEASE_Z = 0.18
    CARRY_CLEARANCE_Z = 0.25
    SAFE_CARRY_ARM_JOINTS = [
        1.445009902188274,
        -1.3882526130365052,
        1.517106999218899,
        0.44638840927472156,
        -0.08897088569736719,
    ]

    def __init__(self, logger):
        super().__init__(logger)
        self._cancelled = False

    @property
    def name(self):
        return "drop_cube_in_basket"

    def guidelines(self):
        return (
            "Use after pick_up_cube succeeds to put the held cube into a basket. "
            "The basket may be in a fixed area, but this skill still finds it with "
            "the camera. It first moves the held cube into the arm node's lifted "
            "joint-space carry pose, then aligns the base, moves the arm above the "
            "basket, lowers a little, opens the gripper, waits for the cube to fall, "
            "lifts the arm, and checks that the cube is no longer in the gripper. "
            "Retry parameters: "
            "forward_offset_m and lateral_offset_m shift the drop point; "
            "basket_height_m tunes the release height; max_scan_steps controls search."
        )

    def guidelines_when_running(self):
        return (
            "If BASKET_NOT_FOUND, retry with larger max_scan_steps or reposition the robot "
            "toward the fixed basket area. If IK_FAILED or DROP_VERIFY_FAILED, retry with "
            "small forward_offset_m/lateral_offset_m adjustments such as +/-0.03."
        )

    def execute(
        self,
        forward_offset_m: float = 0.0,
        lateral_offset_m: float = 0.0,
        basket_height_m: float = 0.08,
        max_scan_steps: int = 10,
        require_grasp: bool = True,
        strict_verification: bool = False,
    ):
        """Drop the currently held cube into a basket.

        Args:
            forward_offset_m: Retry adjustment in meters; positive drops farther forward.
            lateral_offset_m: Retry adjustment in meters; positive shifts left in base_link.
            basket_height_m: Approximate basket rim height above the floor.
            max_scan_steps: Number of rotate-and-detect attempts before giving up.
            require_grasp: If True, fail early when the gripper is clearly empty.
            strict_verification: If True, uncertain post-drop verification is failure.
        """
        self._cancelled = False
        if not self._interfaces_ready():
            return "Required robot interfaces are not available", SkillResult.FAILURE

        if require_grasp:
            held, clear_empty, detail = self._holding_state()
            if clear_empty and not held:
                return f"NO_CUBE_HELD: No cube is held in the gripper ({detail})", SkillResult.FAILURE

        self._feedback("Move arm to lifted carry pose")
        if not self._prepare_arm_for_basket_search():
            return "ARM_INIT_FAILED: Could not move arm to lifted carry pose", SkillResult.FAILURE

        self.head.set_position(self.HEAD_FLOOR_DEG)
        time.sleep(0.6)

        self._feedback("Find basket")
        detection = self._find_and_align_basket(max_scan_steps=max(1, int(max_scan_steps)))
        if self._cancelled:
            return "Drop cube cancelled", SkillResult.CANCELLED
        if detection is None:
            return "BASKET_NOT_FOUND: No basket detected", SkillResult.FAILURE

        annotated = annotate_detection(self.main_image, detection)
        self._feedback(f"Basket detected: {detection.as_dict()}", annotated)

        x, y, release_z = self._estimate_drop_pose(
            detection=detection,
            basket_height_m=basket_height_m,
            forward_offset_m=forward_offset_m,
            lateral_offset_m=lateral_offset_m,
        )
        above_z = max(self.SAFE_Z, release_z + 0.075)
        self.logger.info(f"[DropCubeInBasket] estimated pose x={x:.3f}, y={y:.3f}, release_z={release_z:.3f}")

        if not self._pose_is_reachable(x, y, above_z) or not self._pose_is_reachable(x, y, release_z):
            return f"IK_FAILED: Estimated basket pose is unreachable x={x:.3f}, y={y:.3f}, z={release_z:.3f}", SkillResult.FAILURE

        self._feedback("Move arm above basket")
        if not self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=above_z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=2.0,
            blocking=True,
        ):
            return "MOVE_FAILED: Could not move above basket", SkillResult.FAILURE

        self._feedback("Lower slightly")
        if not self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=release_z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=1.0,
            blocking=True,
        ):
            return "MOVE_FAILED: Could not lower to release height", SkillResult.FAILURE

        self._feedback("Open gripper")
        opened = self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=0.7, blocking=True)
        if not opened:
            opened = self.manipulation.move_to_cartesian_pose(
                x=x,
                y=y,
                z=release_z,
                roll=self.ROLL,
                pitch=self.PITCH_DOWN,
                yaw=self.YAW_CENTER,
                duration=0.7,
                blocking=True,
                gripper_position=self.GRIPPER_OPEN_POSITION,
            )
        if not opened:
            return "GRIPPER_FAILED: Gripper open failed", SkillResult.FAILURE

        self._feedback("Wait for cube to drop")
        time.sleep(0.9)

        self._feedback("Lift arm")
        if not self.manipulation.move_to_cartesian_pose(
            x=x,
            y=y,
            z=above_z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=1.2,
            blocking=True,
            gripper_position=self.GRIPPER_OPEN_POSITION,
        ):
            return "MOVE_FAILED: Lift after release failed", SkillResult.FAILURE

        self._feedback("Check whether cube left gripper and is in basket area")
        verified, clear_still_held, detail = self._verify_drop()
        if verified:
            return f"DROP_SUCCESS: Cube released into basket area ({detail})", SkillResult.SUCCESS
        if clear_still_held:
            return f"DROP_VERIFY_FAILED: Cube may still be in gripper ({detail})", SkillResult.FAILURE
        if strict_verification:
            return f"DROP_UNCERTAIN: Could not verify cube in basket ({detail})", SkillResult.FAILURE
        return f"DROP_SUCCESS_UNCERTAIN: Gripper opened and drop motion completed, but visual verification is uncertain ({detail})", SkillResult.SUCCESS

    def cancel(self):
        self._cancelled = True
        self._stop_base()
        return "Drop cube cancelled"

    def _interfaces_ready(self) -> bool:
        return self.manipulation is not None and self.mobility is not None and self.head is not None

    def _feedback(self, message: str, image_b64: str | None = None):
        self.logger.info(f"[DropCubeInBasket] {message}")
        self._send_feedback(message, image_b64)

    def _find_and_align_basket(self, max_scan_steps: int) -> VisionDetection | None:
        detection = None
        scans = 0
        align_steps = 0

        while scans < max_scan_steps and not self._cancelled:
            detection = detect_basket(self.main_image)
            if detection is None or detection.confidence < 0.34:
                self._feedback(f"Find basket: scan direction {scans + 1}/{max_scan_steps}")
                if not self.mobility.rotate(self.SEARCH_ROTATION_RAD):
                    self._turn_base(angular_z=0.35, duration=0.75)
                scans += 1
                time.sleep(0.35)
                continue

            centered = abs(detection.x_error) <= self.CENTER_TOLERANCE
            close_enough = max(detection.width, detection.height) >= self.NEAR_SIZE or detection.y_center >= self.NEAR_Y
            if centered and close_enough:
                return detection

            if not centered:
                angle = -max(-self.MAX_ROTATE_STEP_RAD, min(self.MAX_ROTATE_STEP_RAD, detection.x_error * self.ROTATE_GAIN_RAD))
                self._feedback(f"Align base to basket: x_error={detection.x_error:.2f}, rotate={angle:.2f}rad")
                if not self.mobility.rotate(angle):
                    self._turn_base(angular_z=0.35 if angle > 0 else -0.35, duration=min(0.8, abs(angle) / 0.35 + 0.15))
                time.sleep(0.35)
            elif not close_enough:
                self._feedback("Move closer to basket")
                self._drive_forward(duration=0.55, speed=0.08)
                time.sleep(0.35)

            align_steps += 1
            if align_steps >= max_scan_steps:
                break

        return detection

    def _estimate_drop_pose(
        self,
        detection: VisionDetection,
        basket_height_m: float,
        forward_offset_m: float,
        lateral_offset_m: float,
    ) -> tuple[float, float, float]:
        apparent_size = max(detection.width, detection.height)
        x_from_size = 0.34 - max(0.0, apparent_size - 0.10) * 0.55
        x_from_y = 0.34 - max(0.0, detection.y_center - 0.42) * 0.28
        x = 0.50 * x_from_size + 0.50 * x_from_y + forward_offset_m
        x = max(0.18, min(0.36, x))

        y = (0.5 - detection.x_center) * 0.24 + lateral_offset_m
        y = max(-0.14, min(0.14, y))

        basket_height_m = max(0.02, min(0.16, basket_height_m))
        release_z = basket_height_m + 0.045
        release_z = max(self.MIN_RELEASE_Z, min(self.MAX_RELEASE_Z, release_z))
        return x, y, release_z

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

    def _verify_drop(self) -> tuple[bool, bool, str]:
        time.sleep(0.5)
        wrist_cube = detect_cube(self.wrist_image)
        basket = detect_basket(self.main_image)
        held, clear_empty, gripper_detail = self._holding_state()

        if not held and (wrist_cube is None or wrist_cube.confidence < 0.25):
            basket_detail = basket.as_dict() if basket else None
            return True, False, f"gripper_empty=True; basket={basket_detail}; {gripper_detail}"
        if held and wrist_cube is not None and wrist_cube.confidence >= 0.35:
            return False, True, f"wrist_cube={wrist_cube.as_dict()}; {gripper_detail}"
        if clear_empty:
            return True, False, f"gripper_clear_empty=True; basket={basket.as_dict() if basket else None}; {gripper_detail}"
        return False, False, f"wrist_cube={wrist_cube.as_dict() if wrist_cube else None}; basket={basket.as_dict() if basket else None}; {gripper_detail}"

    def _holding_state(self) -> tuple[bool, bool, str]:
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

        held_by_position = position is not None and position < 0.08
        clear_empty = position is not None and position > 0.35
        held_by_effort = effort is not None and effort >= 8.0
        detail = f"gripper_position={position}, gripper_effort={effort}"
        return held_by_position or held_by_effort, clear_empty and not held_by_effort, detail

    def _prepare_arm_for_basket_search(self) -> bool:
        """Move a random post-pick pose into a lifted joint-space carry pose."""
        try:
            self.manipulation.torque_on()
        except Exception as exc:
            self.logger.warning(f"[DropCubeInBasket] torque_on failed during carry init: {exc}")

        gripper_position = self._current_gripper_position()
        self._lift_current_pose_to_clearance(gripper_position=gripper_position)
        carried = self._move_to_lifted_carry_pose(gripper_position=gripper_position, duration=3.0)
        if carried:
            time.sleep(0.4)
            return True
        return False

    def _lift_current_pose_to_clearance(self, gripper_position: float | None) -> bool:
        ee = self.manipulation.get_current_end_effector_pose()
        if ee is None:
            self.logger.warning("[DropCubeInBasket] No current EE pose during carry init; skipping vertical lift")
            return True

        current = ee.get("position", {})
        cur_z = float(current.get("z", 0.0))
        if cur_z >= self.CARRY_CLEARANCE_Z:
            return True

        rpy = self.manipulation.get_current_orientation_rpy() or {}
        success = self.manipulation.move_to_cartesian_pose(
            x=float(current.get("x", 0.12)),
            y=float(current.get("y", 0.0)),
            z=self.CARRY_CLEARANCE_Z,
            roll=float(rpy.get("roll", self.ROLL)),
            pitch=float(rpy.get("pitch", self.PITCH_DOWN)),
            yaw=float(rpy.get("yaw", self.YAW_CENTER)),
            duration=1.5,
            blocking=True,
            gripper_position=gripper_position,
        )
        if not success:
            self.logger.warning("[DropCubeInBasket] Failed to lift current pose to clearance during carry init")
        return success

    def _move_to_lifted_carry_pose(self, gripper_position: float | None, duration: float) -> bool:
        gripper = 0.0 if gripper_position is None else float(gripper_position)
        return self.manipulation.move_to_joint_positions(
            joint_positions=[*self.SAFE_CARRY_ARM_JOINTS, gripper],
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
