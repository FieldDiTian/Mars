#!/usr/bin/env python3
"""
Pick up a small cube from the floor.

The skill scans with the head camera, aligns the base until the cube is in
front of the arm, estimates a reachable grasp pose, performs an IK-checked
top-down grasp, then verifies the grasp using wrist vision and gripper state.
"""

import math
import time
import base64
import json
import shutil
from pathlib import Path

from brain_client.skill_types import Interface, InterfaceType, RobotState, RobotStateType, Skill, SkillResult
from skills import _cube_vision
from skills._cube_vision import VisionDetection, annotate_detection, detect_cube, detect_cubes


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
    MAIN_CAMERA_CLEAR_X = 0.05
    MAIN_CAMERA_CLEAR_Y = 0.08
    MAIN_CAMERA_CLEAR_Z = 0.16
    MAIN_CAMERA_CLEAR_TRAVEL_Z = 0.28
    MAIN_CAMERA_CLEAR_PITCH = 0.0
    MAIN_CAMERA_CLEAR_YAW = 1.57
    PRE_GRASP_Z = 0.125
    LIFT_Z = 0.155
    MIN_GRASP_Z = 0.023
    MAX_GRASP_Z = 0.055

    ROTATE_GAIN_RAD = 0.95
    MAX_ROTATE_STEP_RAD = 0.32
    CENTER_TOLERANCE = 0.08
    NEAR_SIZE = 0.060
    NEAR_Y = 0.58
    SEARCH_ROTATION_RAD = math.radians(28.0)
    DEBUG_ROOT = Path("/tmp/pick_up_cube_debug")
    DEBUG_KEEP_RUNS = 8
    WHITE_GROUND_MIN_LOWER_RATIO = 0.24
    WHITE_GROUND_MIN_BOTTOM_RATIO = 0.22
    WHITE_GROUND_FORWARD_LOWER_RATIO = 0.30
    WHITE_SUPPORT_MIN_RATIO = 0.30
    WHITE_GROUND_RECOVERY_STEPS = 4
    BASE_CMD_INTERVAL_S = 0.08
    MIN_PICKABLE_SIZE = 0.025
    MAX_PICKABLE_SIZE = 0.165
    MAX_PICKABLE_AREA = 0.018
    MIN_PICKABLE_Y = 0.42
    MAX_PICKABLE_BOTTOM = 0.935
    WRIST_TARGET_X = 0.50
    WRIST_TARGET_Y = 0.58
    WRIST_REFINE_STEPS = 7
    WRIST_REFINE_CONFIDENCE = 0.35
    WRIST_REFINE_MIN_AREA = 0.0030
    WRIST_FORWARD_GAIN_M = 0.22
    WRIST_LATERAL_GAIN_M = 0.24
    WRIST_MAX_NUDGE_M = 0.040
    WRIST_MAX_TOTAL_NUDGE_M = 0.200
    WRIST_READY_X_TOLERANCE = 0.065
    WRIST_READY_MIN_Y = 0.46
    WRIST_READY_MAX_Y = 0.80
    WRIST_CLOSE_X_MIN = 0.36
    WRIST_CLOSE_X_MAX = 0.66
    WRIST_CLOSE_MIN_Y = 0.55
    WRIST_CLOSE_MAX_Y = 0.96

    def __init__(self, logger):
        super().__init__(logger)
        self._cancelled = False
        self._debug_run_dir: Path | None = None
        self._debug_snapshot_index = 0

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
        strict_verification: bool = True,
        fast_execution: bool = False,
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
            fast_execution: Accepted for agent compatibility; this baseline performs one fresh attempt.
        """
        self._cancelled = False
        self._start_debug_run()
        close_strength = max(0.05, min(0.45, float(close_strength)))

        if not self._interfaces_ready():
            return "Required robot interfaces are not available", SkillResult.FAILURE
        if self._debug_run_dir is not None:
            self._feedback(f"Debug snapshots: {self._debug_run_dir}")

        self._feedback("Move gripper to safe lifted initial pose")
        safe_initial, safe_detail = self.move_to_safe_initial_pose()
        if not safe_initial and "joint_target_not_reached" in safe_detail:
            self._feedback("Safe init joint command did not move arm; reboot arm servos once")
            try:
                if self.manipulation.reboot_servos():
                    time.sleep(1.0)
                    safe_initial, safe_detail = self.move_to_safe_initial_pose()
            except Exception as exc:
                self.logger.warning(f"[PickUpCube] automatic arm reboot during safe init failed: {exc}")
        if not safe_initial:
            self._save_debug_snapshot("safe_initial_failed")
            return f"ARM_INIT_FAILED_UNSAFE_GRIPPER_HEIGHT: {safe_detail}", SkillResult.FAILURE
        self._save_debug_snapshot("safe_initial")

        self._feedback("Move arm out of main camera view")
        if not self.move_to_main_camera_clear_pose():
            self._save_debug_snapshot("main_camera_clear_failed")
            return "ARM_INIT_FAILED_MAIN_CAMERA_BLOCKED: Could not move arm to main-camera-clear pose", SkillResult.FAILURE
        self._save_debug_snapshot("main_camera_clear")

        self._feedback("Tilt head down to look for cube")
        previous_main_image = self.main_image
        self.head.set_position(self.HEAD_FLOOR_DEG)
        time.sleep(0.8)
        self._wait_for_fresh_image("main_image", previous_main_image, timeout_s=1.0)
        self._save_debug_snapshot("fresh_main_before_boundary_check")

        boundary_ok, boundary_detail = self._recover_to_white_ground_if_needed()
        if not boundary_ok:
            self._save_debug_snapshot("white_ground_boundary_failed")
            return f"WHITE_GROUND_NOT_VISIBLE: {boundary_detail}", SkillResult.FAILURE

        self._feedback("Detect cube")
        detection, detection_failure = self._find_and_align_cube(max_scan_steps=max(1, int(max_scan_steps)))
        if self._cancelled:
            return "Pick up cube cancelled", SkillResult.CANCELLED
        if detection is None:
            self._save_debug_snapshot("cube_not_found")
            return detection_failure or "CUBE_NOT_FOUND: No cube detected on white ground", SkillResult.FAILURE

        annotated = annotate_detection(self.main_image, detection)
        self._feedback(f"Cube detected: {detection.as_dict()}", annotated)
        self._save_debug_snapshot("cube_detected", target_detection=detection)

        self._feedback("Estimate cube position")
        x, y, grasp_z = self._estimate_grasp_pose(
            detection=detection,
            cube_size_m=cube_size_m,
            forward_offset_m=forward_offset_m,
            lateral_offset_m=lateral_offset_m,
            grasp_z_offset_m=grasp_z_offset_m,
        )
        self.logger.info(f"[PickUpCube] estimated pose x={x:.3f}, y={y:.3f}, z={grasp_z:.3f}")
        target_pose = {"x": x, "y": y, "grasp_z": grasp_z, "pre_grasp_z": self.PRE_GRASP_Z}
        self._save_debug_snapshot("estimated_pose", target_detection=detection, target_pose=target_pose)

        self._feedback("Check IK")
        if not self._pose_is_reachable(x, y, self.PRE_GRASP_Z) or not self._pose_is_reachable(x, y, grasp_z):
            self._save_debug_snapshot("ik_failed", target_detection=detection, target_pose=target_pose)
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
            self._save_debug_snapshot("pre_grasp_move_failed", target_detection=detection, target_pose=target_pose)
            return "MOVE_FAILED: Could not move to pre-grasp pose", SkillResult.FAILURE
        self._save_debug_snapshot("pre_grasp", target_detection=detection, target_pose=target_pose)

        x, y, wrist_detail, wrist_ready = self._refine_pregrasp_from_wrist(x=x, y=y, z=self.PRE_GRASP_Z)
        target_pose.update({"x": x, "y": y, "wrist_refine": wrist_detail, "wrist_ready": wrist_ready})
        self._feedback(f"Wrist pre-grasp check: {wrist_detail}")
        self._save_debug_snapshot("after_wrist_pregrasp_refine", target_detection=detection, target_pose=target_pose)
        if not wrist_ready:
            return f"WRIST_NOT_GRASP_READY: {wrist_detail}", SkillResult.FAILURE

        self._feedback("Descend")
        previous_wrist_before_descent = self.wrist_image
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
            self._save_debug_snapshot("descent_failed", target_detection=detection, target_pose=target_pose)
            return "MOVE_FAILED: Descent failed", SkillResult.FAILURE
        self._wait_for_fresh_image("wrist_image", previous_wrist_before_descent, timeout_s=0.8)
        self._save_debug_snapshot("at_grasp_height_before_close", target_detection=detection, target_pose=target_pose)
        pre_close_wrist = self._select_wrist_grasp_candidate(self.wrist_image)
        if not self._wrist_detection_ready_to_close(pre_close_wrist):
            detail = pre_close_wrist.as_dict() if pre_close_wrist is not None else None
            self._feedback(f"Abort close: wrist cube is not centered under gripper ({detail})")
            self._save_debug_snapshot("pre_close_wrist_not_ready", target_detection=detection, target_pose=target_pose)
            self.manipulation.move_to_cartesian_pose(
                x=x,
                y=y,
                z=self.PRE_GRASP_Z,
                roll=self.ROLL,
                pitch=self.PITCH_DOWN,
                yaw=self.YAW_CENTER,
                duration=0.8,
                blocking=True,
                gripper_position=self.GRIPPER_OPEN,
            )
            return f"WRIST_NOT_GRASP_READY_AFTER_DESCENT: wrist_cube={detail}", SkillResult.FAILURE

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
            self._save_debug_snapshot("close_failed", target_detection=detection, target_pose=target_pose)
            return "GRIPPER_FAILED: Gripper close failed", SkillResult.FAILURE
        time.sleep(0.4)
        self._save_debug_snapshot("after_close", target_detection=detection, target_pose=target_pose)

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
            self._save_debug_snapshot("lift_failed", target_detection=detection, target_pose=target_pose)
            return "MOVE_FAILED: Lift failed", SkillResult.FAILURE
        self._save_debug_snapshot("after_lift", target_detection=detection, target_pose=target_pose)

        self._feedback("Verify grasp")
        verified, clear_empty, detail = self._verify_grasp(close_strength=close_strength)
        self._save_debug_snapshot("verify_grasp", target_detection=detection, target_pose=target_pose)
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

    def _wait_for_fresh_image(self, attr_name: str, previous_b64: str | None, timeout_s: float = 1.0) -> str | None:
        deadline = time.time() + timeout_s
        latest = getattr(self, attr_name, None)
        while time.time() < deadline:
            latest = getattr(self, attr_name, None)
            if latest and (previous_b64 is None or latest != previous_b64):
                return latest
            time.sleep(0.05)
        return latest

    def _start_debug_run(self):
        self._debug_snapshot_index = 0
        self._cleanup_debug_runs()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        millis = int((time.time() % 1.0) * 1000)
        self._debug_run_dir = self.DEBUG_ROOT / f"{stamp}_{millis:03d}"
        try:
            self._debug_run_dir.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] could not create debug directory: {exc}")
            self._debug_run_dir = None

    def _cleanup_debug_runs(self):
        try:
            if not self.DEBUG_ROOT.exists():
                return
            runs = sorted(
                [path for path in self.DEBUG_ROOT.iterdir() if path.is_dir()],
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            keep_existing = max(0, self.DEBUG_KEEP_RUNS - 1)
            for old_run in runs[keep_existing:]:
                shutil.rmtree(old_run, ignore_errors=True)
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] debug cleanup failed: {exc}")

    def _save_debug_snapshot(
        self,
        stage: str,
        target_detection: VisionDetection | None = None,
        target_pose: dict[str, object] | None = None,
    ) -> Path | None:
        if self._debug_run_dir is None:
            return None
        try:
            self._debug_snapshot_index += 1
            safe_stage = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stage.lower())
            prefix = f"{self._debug_snapshot_index:02d}_{safe_stage[:56]}"
            candidates = detect_cubes(self.main_image, max_candidates=12)
            selected = self._select_cube_on_white_ground(candidates, self.main_image)
            wrist_detection = self._select_wrist_grasp_candidate(self.wrist_image)
            images = {
                "main": self._write_b64_image(f"{prefix}_main.jpg", self.main_image),
                "main_detected": self._write_b64_image(
                    f"{prefix}_main_detected.jpg",
                    annotate_detection(self.main_image, selected),
                ),
                "wrist": self._write_b64_image(f"{prefix}_wrist.jpg", self.wrist_image),
                "wrist_detected": self._write_b64_image(
                    f"{prefix}_wrist_detected.jpg",
                    annotate_detection(self.wrist_image, wrist_detection),
                ),
            }
            if target_detection is not None:
                images["main_target"] = self._write_b64_image(
                    f"{prefix}_main_target.jpg",
                    annotate_detection(self.main_image, target_detection),
                )
            metadata = {
                "stage": stage,
                "timestamp": time.time(),
                "white_ground": self._white_ground_metrics(self.main_image),
                "target_detection": target_detection.as_dict() if target_detection else None,
                "selected_detection": selected.as_dict() if selected else None,
                "current_main_candidates": [candidate.as_dict() for candidate in candidates],
                "current_wrist_detection": wrist_detection.as_dict() if wrist_detection else None,
                "target_pose": target_pose,
                "images": {name: str(path) for name, path in images.items() if path is not None},
                "arm_state": self._arm_state_snapshot(),
            }
            path = self._debug_run_dir / f"{prefix}.json"
            path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
            return path
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] failed to save debug snapshot '{stage}': {exc}")
            return None

    def _write_b64_image(self, filename: str, image_b64: str | None) -> Path | None:
        if self._debug_run_dir is None or not image_b64:
            return None
        try:
            path = self._debug_run_dir / filename
            path.write_bytes(base64.b64decode(image_b64))
            return path
        except Exception as exc:
            self.logger.warning(f"[PickUpCube] failed to write debug image {filename}: {exc}")
            return None

    def _arm_state_snapshot(self) -> dict[str, list[float] | list[str]] | None:
        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None:
            return None
        snapshot: dict[str, list[float] | list[str]] = {}
        names = list(getattr(arm_state, "name", []) or [])
        if names:
            snapshot["name"] = [str(name) for name in names]
        for field in ("position", "velocity", "effort"):
            values = getattr(arm_state, field, None)
            if values is not None:
                snapshot[field] = [float(value) for value in values]
        return snapshot

    def _find_and_align_cube(self, max_scan_steps: int) -> tuple[VisionDetection | None, str | None]:
        detection = None
        scans = 0
        align_steps = 0
        tracked_detection: VisionDetection | None = None
        max_align_steps = max(max_scan_steps, max_scan_steps * 2)
        last_failure = "CUBE_NOT_FOUND: No cube detected on white ground"

        while scans < max_scan_steps and not self._cancelled:
            previous_main = self.main_image
            self._wait_for_fresh_image("main_image", previous_main, timeout_s=0.45)
            metrics = self._white_ground_metrics(self.main_image)
            if not self._white_ground_is_safe(metrics):
                last_failure = f"WHITE_GROUND_BOUNDARY: {metrics}"
                self._feedback("White ground boundary low; backing up before searching")
                self._save_debug_snapshot(f"scan_{scans + 1}_white_boundary_recover")
                self._drive_backward(duration=0.65, speed=0.07)
                scans += 1
                time.sleep(0.25)
                continue

            candidates = detect_cubes(self.main_image, max_candidates=12)
            ranked_candidates = self._rank_cube_candidates_on_white_ground(candidates, self.main_image)
            detection = self._select_tracked_cube(ranked_candidates, tracked_detection)
            if detection is None or detection.confidence < 0.35:
                self._feedback(f"Detect cube: scan direction {scans + 1}/{max_scan_steps}")
                self._save_debug_snapshot(f"scan_{scans + 1}_cube_not_visible")
                self._turn_base(angular_z=0.32, duration=0.75)
                scans += 1
                time.sleep(0.35)
                continue

            tracked_detection = detection
            self._save_debug_snapshot(f"scan_{scans + 1}_cube_candidate", target_detection=detection)
            centered = abs(detection.x_error) <= self.CENTER_TOLERANCE
            close_enough = max(detection.width, detection.height) >= self.NEAR_SIZE or detection.y_center >= self.NEAR_Y
            last_failure = (
                f"CUBE_NOT_ALIGNED: x_error={detection.x_error:.3f}, "
                f"y_center={detection.y_center:.3f}, size={max(detection.width, detection.height):.3f}"
            )
            if centered and close_enough:
                return detection, None

            if not centered:
                angle = -max(-self.MAX_ROTATE_STEP_RAD, min(self.MAX_ROTATE_STEP_RAD, detection.x_error * self.ROTATE_GAIN_RAD))
                self._feedback(f"Align base to cube: x_error={detection.x_error:.2f}, rotate={angle:.2f}rad")
                self._save_debug_snapshot(f"scan_{scans + 1}_align_base_to_cube", target_detection=detection)
                self._turn_base(angular_z=0.30 if angle > 0 else -0.30, duration=min(0.8, abs(angle) / 0.30 + 0.15))
                time.sleep(0.35)
            elif not close_enough:
                if not self._white_ground_allows_forward(metrics):
                    last_failure = f"WHITE_GROUND_FORWARD_BLOCKED: {metrics}"
                    self._feedback("Cube is not close, but white boundary is too low for forward motion; backing up")
                    self._save_debug_snapshot(f"scan_{scans + 1}_forward_blocked_by_boundary", target_detection=detection)
                    self._drive_backward(duration=0.55, speed=0.06)
                    time.sleep(0.25)
                    scans += 1
                    continue
                self._feedback("Move closer to cube")
                self._save_debug_snapshot(f"scan_{scans + 1}_approach_cube", target_detection=detection)
                self._drive_forward(duration=0.55, speed=0.08)
                time.sleep(0.35)

            align_steps += 1
            if align_steps >= max_align_steps:
                break

        return None, last_failure

    def _recover_to_white_ground_if_needed(self) -> tuple[bool, str]:
        last_metrics = self._white_ground_metrics(self.main_image)
        for step in range(self.WHITE_GROUND_RECOVERY_STEPS + 1):
            if self._white_ground_is_safe(last_metrics):
                return True, f"white_ground={last_metrics}"
            if step >= self.WHITE_GROUND_RECOVERY_STEPS:
                break
            self._feedback(f"White ground boundary low; back up step {step + 1}/{self.WHITE_GROUND_RECOVERY_STEPS}")
            self._save_debug_snapshot(f"white_ground_recovery_step_{step + 1}")
            previous_main = self.main_image
            self._drive_backward(duration=0.7, speed=0.07)
            self._wait_for_fresh_image("main_image", previous_main, timeout_s=0.8)
            time.sleep(0.2)
            last_metrics = self._white_ground_metrics(self.main_image)
        return False, f"white_ground={last_metrics}"

    def _white_ground_metrics(self, image_b64: str | None) -> dict[str, float] | None:
        cv2 = getattr(_cube_vision, "cv2", None)
        np = getattr(_cube_vision, "np", None)
        if cv2 is None or np is None:
            return None
        image = _cube_vision.decode_b64_image(image_b64)
        if image is None:
            return None
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        white = (sat <= 55) & (val >= 145)
        lower = white[int(h * 0.55) :, :]
        bottom = white[int(h * 0.75) :, :]
        center_bottom = white[int(h * 0.65) :, int(w * 0.25) : int(w * 0.75)]
        return {
            "lower_white_ratio": round(float(np.count_nonzero(lower)) / float(max(1, lower.size)), 3),
            "bottom_white_ratio": round(float(np.count_nonzero(bottom)) / float(max(1, bottom.size)), 3),
            "center_bottom_white_ratio": round(
                float(np.count_nonzero(center_bottom)) / float(max(1, center_bottom.size)),
                3,
            ),
        }

    def _white_ground_is_safe(self, metrics: dict[str, float] | None) -> bool:
        if metrics is None:
            return True
        return (
            metrics.get("lower_white_ratio", 0.0) >= self.WHITE_GROUND_MIN_LOWER_RATIO
            and metrics.get("bottom_white_ratio", 0.0) >= self.WHITE_GROUND_MIN_BOTTOM_RATIO
        )

    def _white_ground_allows_forward(self, metrics: dict[str, float] | None) -> bool:
        if metrics is None:
            return True
        return (
            metrics.get("lower_white_ratio", 0.0) >= self.WHITE_GROUND_FORWARD_LOWER_RATIO
            and metrics.get("bottom_white_ratio", 0.0) >= self.WHITE_GROUND_MIN_BOTTOM_RATIO
        )

    def _select_cube_on_white_ground(
        self,
        candidates: list[VisionDetection],
        image_b64: str | None,
    ) -> VisionDetection | None:
        ranked = self._rank_cube_candidates_on_white_ground(candidates, image_b64)
        return ranked[0][1] if ranked else None

    def _rank_cube_candidates_on_white_ground(
        self,
        candidates: list[VisionDetection],
        image_b64: str | None,
    ) -> list[tuple[float, VisionDetection]]:
        pickable: list[tuple[float, VisionDetection]] = []
        for candidate in candidates:
            support = self._candidate_white_support(candidate, image_b64)
            if not self._candidate_is_pickable_on_white(candidate, support):
                continue
            pickable.append((self._white_ground_candidate_score(candidate, support), candidate))
        return sorted(pickable, key=lambda item: item[0], reverse=True)

    def _select_tracked_cube(
        self,
        ranked_candidates: list[tuple[float, VisionDetection]],
        previous: VisionDetection | None,
    ) -> VisionDetection | None:
        if not ranked_candidates:
            return None
        if previous is None:
            return ranked_candidates[0][1]

        previous_size = max(previous.width, previous.height)
        top_score, top_candidate = ranked_candidates[0]
        best: tuple[float, float, VisionDetection] | None = None
        for candidate_score, candidate in ranked_candidates:
            candidate_size = max(candidate.width, candidate.height)
            track_distance = (
                1.45 * abs(candidate.y_center - previous.y_center)
                + 1.10 * abs(candidate_size - previous_size)
                + 0.35 * abs(candidate.x_center - previous.x_center)
                - 0.10 * candidate_score
            )
            if best is None or track_distance < best[0]:
                best = (track_distance, candidate_score, candidate)

        if best is not None and best[0] <= 0.30 and best[1] >= top_score - 0.04:
            return best[2]
        return top_candidate

    def _candidate_is_pickable_on_white(
        self,
        detection: VisionDetection,
        support: dict[str, float] | None,
    ) -> bool:
        if detection.confidence < 0.35:
            return False
        apparent_size = max(detection.width, detection.height)
        if apparent_size < self.MIN_PICKABLE_SIZE or apparent_size > self.MAX_PICKABLE_SIZE:
            return False
        if apparent_size > 0.115 and detection.y_center < 0.58:
            return False
        if (
            detection.source == "opencv:color:orange"
            and detection.width > 0.085
            and detection.height > 0.110
            and detection.y_center < 0.60
        ):
            return False
        if detection.area > self.MAX_PICKABLE_AREA:
            return False
        left = detection.x_center - detection.width / 2.0
        right = detection.x_center + detection.width / 2.0
        top = detection.y_center - detection.height / 2.0
        bottom = detection.y_center + detection.height / 2.0
        if left <= 0.02 or right >= 0.98 or top <= 0.20 or bottom >= self.MAX_PICKABLE_BOTTOM:
            return False
        if detection.y_center < self.MIN_PICKABLE_Y:
            return False
        if support is not None and support.get("below_white_ratio", 0.0) < self.WHITE_SUPPORT_MIN_RATIO:
            return False
        return True

    def _candidate_white_support(self, detection: VisionDetection, image_b64: str | None) -> dict[str, float] | None:
        cv2 = getattr(_cube_vision, "cv2", None)
        np = getattr(_cube_vision, "np", None)
        if cv2 is None or np is None:
            return None
        image = _cube_vision.decode_b64_image(image_b64)
        if image is None:
            return None
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 145)
        x1 = max(0, int((detection.x_center - detection.width / 2.0 - 0.04) * w))
        x2 = min(w, int((detection.x_center + detection.width / 2.0 + 0.04) * w))
        y1 = max(0, int((detection.y_center - detection.height / 2.0 - 0.03) * h))
        y_mid = min(h, int((detection.y_center + detection.height / 2.0 + 0.03) * h))
        y_bottom = int((detection.y_center + detection.height / 2.0) * h)
        y2 = min(h, y_bottom + max(8, int(0.08 * h)))
        surround = white[y1:y_mid, x1:x2]
        below = white[y_bottom:y2, x1:x2]
        return {
            "below_white_ratio": round(float(np.count_nonzero(below)) / float(max(1, below.size)), 3),
            "surround_white_ratio": round(float(np.count_nonzero(surround)) / float(max(1, surround.size)), 3),
        }

    def _white_ground_candidate_score(
        self,
        detection: VisionDetection,
        support: dict[str, float] | None,
    ) -> float:
        apparent_size = max(detection.width, detection.height)
        size_score = min(1.0, apparent_size / 0.11)
        lower_score = min(1.0, max(0.0, (detection.y_center - self.MIN_PICKABLE_Y) / 0.44))
        center_score = 1.0 - min(1.0, abs(detection.x_center - 0.5) / 0.42)
        support_score = 0.5 if support is None else min(1.0, support.get("below_white_ratio", 0.0))
        return (
            0.22 * detection.confidence
            + 0.22 * size_score
            + 0.20 * lower_score
            + 0.16 * center_score
            + 0.20 * support_score
        )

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

    def _refine_pregrasp_from_wrist(self, x: float, y: float, z: float) -> tuple[float, float, str, bool]:
        base_x = x
        base_y = y
        details: list[str] = []
        for step in range(self.WRIST_REFINE_STEPS):
            previous_wrist = self.wrist_image
            self._wait_for_fresh_image("wrist_image", previous_wrist, timeout_s=0.8)
            detection = self._select_wrist_grasp_candidate(self.wrist_image)
            if detection is None:
                return x, y, "; ".join(details + [f"step={step + 1} no_wrist_cube"]), False
            if self._wrist_detection_ready_to_close(detection):
                return x, y, "; ".join(details + [f"wrist_ready step={step + 1} wrist_cube={detection.as_dict()}"]), True

            dx = (self.WRIST_TARGET_Y - detection.y_center) * self.WRIST_FORWARD_GAIN_M
            dy = -(detection.x_center - self.WRIST_TARGET_X) * self.WRIST_LATERAL_GAIN_M
            dx = max(-self.WRIST_MAX_NUDGE_M, min(self.WRIST_MAX_NUDGE_M, dx))
            dy = max(-self.WRIST_MAX_NUDGE_M, min(self.WRIST_MAX_NUDGE_M, dy))
            refined_x = max(base_x - self.WRIST_MAX_TOTAL_NUDGE_M, min(base_x + self.WRIST_MAX_TOTAL_NUDGE_M, x + dx))
            refined_y = max(base_y - self.WRIST_MAX_TOTAL_NUDGE_M, min(base_y + self.WRIST_MAX_TOTAL_NUDGE_M, y + dy))
            detail = f"step={step + 1} wrist_cube={detection.as_dict()} dx={refined_x - x:.3f}, dy={refined_y - y:.3f}"
            if abs(refined_x - x) < 0.003 and abs(refined_y - y) < 0.003:
                return x, y, "; ".join(details + [f"wrist_not_ready_already_centered {detail}"]), False
            if not self._pose_is_reachable(refined_x, refined_y, z):
                return x, y, "; ".join(details + [f"unreachable_wrist_refine {detail}"]), False
            if not self.manipulation.move_to_cartesian_pose(
                x=refined_x,
                y=refined_y,
                z=z,
                roll=self.ROLL,
                pitch=self.PITCH_DOWN,
                yaw=self.YAW_CENTER,
                duration=0.7,
                blocking=True,
                gripper_position=self.GRIPPER_OPEN,
            ):
                return x, y, "; ".join(details + [f"move_failed {detail}"]), False
            x, y = refined_x, refined_y
            details.append(detail)
            self._save_debug_snapshot(
                f"wrist_pregrasp_refine_step_{step + 1}",
                target_pose={"x": x, "y": y, "z": z, "wrist_refine": detail},
            )
            time.sleep(0.2)

        previous_wrist = self.wrist_image
        self._wait_for_fresh_image("wrist_image", previous_wrist, timeout_s=0.8)
        final_detection = self._select_wrist_grasp_candidate(self.wrist_image)
        final_ready = self._wrist_detection_ready_to_close(final_detection)
        final_detail = final_detection.as_dict() if final_detection is not None else None
        details.append(f"final_wrist_ready={final_ready} wrist_cube={final_detail}")
        return x, y, "; ".join(details), final_ready

    def _select_wrist_grasp_candidate(self, image_b64: str | None) -> VisionDetection | None:
        detections: list[VisionDetection] = []
        wrist_color = self._detect_wrist_color_cube_candidate(image_b64)
        if wrist_color is not None:
            detections.append(wrist_color)
        detections.extend(detect_cubes(image_b64, max_candidates=6))

        scored: list[tuple[float, VisionDetection]] = []
        for detection in detections:
            if detection.confidence < self.WRIST_REFINE_CONFIDENCE or detection.area < self.WRIST_REFINE_MIN_AREA:
                continue
            left = detection.x_center - detection.width / 2.0
            right = detection.x_center + detection.width / 2.0
            top = detection.y_center - detection.height / 2.0
            bottom = detection.y_center + detection.height / 2.0
            if left <= 0.02 or right >= 0.98 or top <= 0.10:
                continue
            if detection.source != "opencv:wrist_color" and bottom >= 0.995:
                continue
            center_score = 1.0 - min(1.0, abs(detection.x_center - self.WRIST_TARGET_X) * 2.0)
            lower_score = min(1.0, max(0.0, (detection.y_center - 0.35) / 0.50))
            area_score = min(1.0, detection.area / 0.020)
            wrist_color_bonus = 0.18 if detection.source == "opencv:wrist_color" else 0.0
            score = 0.40 * center_score + 0.28 * lower_score + 0.20 * area_score + 0.12 * detection.confidence + wrist_color_bonus
            scored.append((score, detection))

        if not scored:
            return None
        return max(scored, key=lambda item: item[0])[1]

    def _detect_wrist_color_cube_candidate(self, image_b64: str | None) -> VisionDetection | None:
        cv2 = getattr(_cube_vision, "cv2", None)
        np = getattr(_cube_vision, "np", None)
        if cv2 is None or np is None:
            return None
        image = _cube_vision.decode_b64_image(image_b64)
        if image is None:
            return None

        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 45, 55]), np.array([179, 255, 255]))
        mask[: int(h * 0.18), :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: tuple[float, VisionDetection] | None = None
        for contour in contours:
            area_px = cv2.contourArea(contour)
            if area_px < w * h * 0.0010 or area_px > w * h * 0.090:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw <= 0 or bh <= 0:
                continue
            x1 = x / float(w)
            x2 = (x + bw) / float(w)
            y1 = y / float(h)
            y2 = (y + bh) / float(h)
            if x1 <= 0.02 or x2 >= 0.98 or y1 <= 0.10 or y2 <= 0.42:
                continue
            width = bw / float(w)
            height = bh / float(h)
            if width < 0.035 or height < 0.035 or width > 0.42 or height > 0.50:
                continue
            aspect = bw / float(bh)
            if aspect < 0.40 or aspect > 2.80:
                continue
            patch = mask[y : y + bh, x : x + bw]
            fill = float(cv2.countNonZero(patch)) / float(max(1, bw * bh))
            if fill < 0.16:
                continue
            x_center = (x + bw / 2.0) / float(w)
            y_center = (y + bh / 2.0) / float(h)
            center_score = 1.0 - min(1.0, abs(x_center - self.WRIST_TARGET_X) * 1.7)
            lower_score = min(1.0, max(0.0, (y_center - 0.38) / 0.50))
            size_score = min(1.0, (width * height) / 0.035)
            bottom_bonus = 0.12 if y2 >= 0.92 else 0.0
            score = 0.30 * fill + 0.25 * center_score + 0.23 * lower_score + 0.22 * size_score + bottom_bonus
            detection = VisionDetection(
                label="cube",
                confidence=float(max(0.0, min(0.92, score))),
                x_center=float(x_center),
                y_center=float(y_center),
                width=float(width),
                height=float(height),
                source="opencv:wrist_color",
            )
            if best is None or score > best[0]:
                best = (score, detection)
        return best[1] if best is not None else None

    def _wrist_detection_ready_to_close(self, detection: VisionDetection | None) -> bool:
        if detection is None:
            return False
        if detection.source == "opencv:wrist_color" and detection.y_center >= self.WRIST_CLOSE_MIN_Y:
            return (
                self.WRIST_CLOSE_X_MIN <= detection.x_center <= self.WRIST_CLOSE_X_MAX
                and detection.y_center <= self.WRIST_CLOSE_MAX_Y
                and detection.width >= 0.055
                and detection.height >= 0.055
            )
        return (
            abs(detection.x_center - self.WRIST_TARGET_X) <= self.WRIST_READY_X_TOLERANCE
            and self.WRIST_READY_MIN_Y <= detection.y_center <= self.WRIST_READY_MAX_Y
        )

    def _wrist_detection_in_gripper(self, detection: VisionDetection | None) -> bool:
        if detection is None:
            return False
        if detection.confidence < self.WRIST_REFINE_CONFIDENCE or detection.area < self.WRIST_REFINE_MIN_AREA:
            return False
        if detection.source == "opencv:wrist_color":
            return (
                0.43 <= detection.x_center <= 0.58
                and 0.70 <= detection.y_center <= 0.96
                and detection.width >= 0.090
                and detection.height >= 0.080
            )
        left = detection.x_center - detection.width / 2.0
        right = detection.x_center + detection.width / 2.0
        top = detection.y_center - detection.height / 2.0
        bottom = detection.y_center + detection.height / 2.0
        return (
            0.45 <= detection.x_center <= 0.58
            and 0.46 <= detection.y_center <= 0.80
            and left > 0.03
            and right < 0.97
            and top > 0.10
            and bottom < 0.98
        )

    def _verify_grasp(self, close_strength: float) -> tuple[bool, bool, str]:
        previous_wrist = self.wrist_image
        time.sleep(0.5)
        self._wait_for_fresh_image("wrist_image", previous_wrist, timeout_s=0.8)
        wrist_detection = self._select_wrist_grasp_candidate(self.wrist_image)
        contact, empty, gripper_detail = self._gripper_contact_state(close_strength=close_strength)

        if self._wrist_detection_in_gripper(wrist_detection) and contact:
            return True, False, f"wrist_camera_cube={wrist_detection.as_dict()}; {gripper_detail}"
        if self._wrist_detection_in_gripper(wrist_detection):
            return False, False, f"centered_wrist_cube_without_gripper_contact={wrist_detection.as_dict()}; {gripper_detail}"
        if empty and wrist_detection is None:
            return False, True, gripper_detail
        if wrist_detection is not None and wrist_detection.confidence < 0.25 and empty:
            return False, True, f"weak_wrist_detection={wrist_detection.as_dict()}; {gripper_detail}"
        if contact:
            return False, False, f"gripper_contact_without_centered_wrist_cube; wrist_detection={wrist_detection.as_dict() if wrist_detection else None}; {gripper_detail}"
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
        open_like = position is not None and position >= self.GRIPPER_OPEN - 0.08
        contact_position_threshold = max(target_closed + 0.065, 0.12)
        empty_position_threshold = max(target_closed + 0.035, 0.10)
        contact_by_position = position is not None and not open_like and position > contact_position_threshold
        empty_by_position = position is not None and (position <= empty_position_threshold or open_like)
        contact_by_effort = effort is not None and effort >= 8.0
        detail = f"gripper_position={position}, gripper_effort={effort}, target={target_closed:.3f}"
        return contact_by_position or contact_by_effort, empty_by_position and not contact_by_effort, detail

    def move_to_main_camera_clear_pose(self) -> bool:
        if not self.manipulation.move_to_cartesian_pose(
            x=self.MAIN_CAMERA_CLEAR_X,
            y=self.MAIN_CAMERA_CLEAR_Y,
            z=self.MAIN_CAMERA_CLEAR_TRAVEL_Z,
            roll=self.ROLL,
            pitch=self.MAIN_CAMERA_CLEAR_PITCH,
            yaw=self.MAIN_CAMERA_CLEAR_YAW,
            duration=1.6,
            blocking=True,
            gripper_position=self.GRIPPER_OPEN,
        ):
            return False
        return self.manipulation.move_to_cartesian_pose(
            x=self.MAIN_CAMERA_CLEAR_X,
            y=self.MAIN_CAMERA_CLEAR_Y,
            z=self.MAIN_CAMERA_CLEAR_Z,
            roll=self.ROLL,
            pitch=self.MAIN_CAMERA_CLEAR_PITCH,
            yaw=self.MAIN_CAMERA_CLEAR_YAW,
            duration=1.0,
            blocking=True,
            gripper_position=self.GRIPPER_OPEN,
        )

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
            blocking=True,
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
        self._drive_base(linear_x=abs(speed), angular_z=0.0, duration=duration)

    def _drive_backward(self, duration: float, speed: float):
        self._drive_base(linear_x=-abs(speed), angular_z=0.0, duration=duration)

    def _turn_base(self, angular_z: float, duration: float):
        self._drive_base(linear_x=0.0, angular_z=angular_z, duration=duration)

    def _drive_base(self, linear_x: float, angular_z: float, duration: float):
        deadline = time.time() + max(0.0, duration)
        while time.time() < deadline and not self._cancelled:
            self.mobility.send_cmd_vel(linear_x=linear_x, angular_z=angular_z)
            time.sleep(self.BASE_CMD_INTERVAL_S)
        self._stop_base()

    def _stop_base(self):
        try:
            self.mobility.send_cmd_vel(linear_x=0.0, angular_z=0.0)
        except Exception:
            pass
