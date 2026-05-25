#!/usr/bin/env python3
"""
Drop a held cube into a basket.

The basket is expected to be in a fixed task area, but this skill still uses
camera search and base alignment so small setup changes do not break the drop.
"""

import math
import time
import importlib
import base64
import json
from pathlib import Path

try:
    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
except Exception:
    rclpy = None
    HistoryPolicy = None
    QoSProfile = None
    ReliabilityPolicy = None
    Image = None

from brain_client.skill_types import Interface, InterfaceType, RobotState, RobotStateType, Skill, SkillResult
from skills import _cube_vision
from skills._bt import Action, Fallback, NodeResult, Retry, Sequence

_cube_vision = importlib.reload(_cube_vision)
VisionDetection = _cube_vision.VisionDetection
annotate_detection = _cube_vision.annotate_detection
detect_basket = _cube_vision.detect_wooden_basket
detect_cube = _cube_vision.detect_cube
detect_cubes = _cube_vision.detect_cubes


class DropCubeInBasket(Skill):
    """Find a basket and release the currently held cube into it."""

    manipulation = Interface(InterfaceType.MANIPULATION)
    mobility = Interface(InterfaceType.MOBILITY)
    head = Interface(InterfaceType.HEAD)
    main_image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)
    wrist_image = RobotState(RobotStateType.LAST_WRIST_CAMERA_IMAGE_B64)

    HEAD_FLOOR_DEG = -22
    ROLL = 0.0
    PITCH_DOWN = 1.55
    YAW_CENTER = 0.0

    GRIPPER_OPEN_PERCENT = 100.0
    GRIPPER_OPEN_POSITION = 0.85

    SEARCH_ROTATION_RAD = math.radians(30.0)
    ROTATE_GAIN_RAD = 0.90
    MAX_ROTATE_STEP_RAD = 0.32
    CENTER_TOLERANCE = 0.08
    ARM_LATERAL_ACCEPT_TOLERANCE = 0.10

    RANGE_TOO_FAR = "TOO_FAR"
    RANGE_GOOD_STANDOFF = "GOOD_STANDOFF"
    RANGE_TOO_CLOSE = "TOO_CLOSE"
    GOOD_STANDOFF_MIN_SIZE = 0.285
    GOOD_STANDOFF_MIN_Y = 0.565
    TOO_CLOSE_SIZE = 0.445
    TOO_CLOSE_Y = 0.720
    GOOD_DEPTH_MIN_M = 0.295
    GOOD_DEPTH_MAX_M = 0.345
    TOO_CLOSE_DEPTH_M = 0.285
    TOO_CLOSE_P20_DEPTH_M = 0.265
    DROP_X_NEUTRAL = 0.325
    DROP_X_MIN = 0.300
    DROP_X_MAX = 0.345
    DEFAULT_BASKET_HEIGHT_M = 0.08
    WRIST_BASKET_TARGET_X = 0.52
    WRIST_BASKET_TARGET_Y = 0.52
    WRIST_REFINE_X_GAIN_M = 0.15
    WRIST_REFINE_Y_GAIN_M = 0.18
    WRIST_REFINE_MAX_X_M = 0.022
    WRIST_REFINE_MAX_Y_M = 0.060
    GRASP_EFFORT_HELD_THRESHOLD = 35.0

    SAFE_Z = 0.22
    MIN_RELEASE_Z = 0.130
    MAX_RELEASE_Z = 0.170
    CARRY_CLEARANCE_Z = 0.25
    SURFACE_STRIP_Z = 0.045
    RELEASE_WIGGLE_STEPS = (
        (0.0, 0.045, 0.0, PITCH_DOWN, YAW_CENTER),
        (0.0, -0.045, 0.0, PITCH_DOWN, YAW_CENTER),
        (-0.030, 0.0, 0.0, PITCH_DOWN, YAW_CENTER),
        (0.030, 0.0, 0.0, PITCH_DOWN, YAW_CENTER),
        (0.0, 0.0, 0.020, PITCH_DOWN - 0.32, YAW_CENTER),
        (0.0, 0.0, 0.020, PITCH_DOWN + 0.24, YAW_CENTER),
        (0.0, -0.050, 0.0, PITCH_DOWN - 0.24, YAW_CENTER),
        (0.0, 0.050, 0.0, PITCH_DOWN + 0.20, YAW_CENTER),
        (0.0, 0.0, 0.025, PITCH_DOWN, -0.42),
        (0.0, 0.0, 0.025, PITCH_DOWN, 0.42),
        (0.0, 0.0, 0.0, PITCH_DOWN, YAW_CENTER),
    )
    SURFACE_STRIP_STEPS = (
        (0.0, 0.0, 0.0, PITCH_DOWN, YAW_CENTER),
        (0.0, 0.080, 0.0, PITCH_DOWN, YAW_CENTER),
        (0.0, -0.080, 0.0, PITCH_DOWN, YAW_CENTER),
        (-0.065, 0.0, 0.0, PITCH_DOWN - 0.24, YAW_CENTER),
        (0.060, 0.0, 0.0, PITCH_DOWN + 0.20, YAW_CENTER),
        (-0.075, 0.0, 0.025, PITCH_DOWN - 0.28, YAW_CENTER),
        (0.0, 0.0, 0.080, PITCH_DOWN - 0.20, YAW_CENTER),
    )
    DEBUG_ROOT = Path("/tmp/drop_cube_in_basket_debug")
    DEBUG_KEEP_RUNS = 6
    BASE_CMD_INTERVAL_S = 0.08
    DEPTH_TOPIC_CANDIDATES = (
        "/mars/main_camera/depth/image_rect_raw",
        "/mars/main_camera/depth",
        "/camera/depth/image_raw",
    )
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
        self._debug_run_dir: Path | None = None
        self._debug_snapshot_index = 0
        self._depth_node = None
        self._depth_sub = None
        self._depth_topic: str | None = None
        self._latest_depth_msg = None
        self._last_basket_range: dict[str, object] | None = None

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
        strict_verification: bool = True,
    ):
        """Drop the currently held cube into a basket.

        BT structure (Sequence — all nodes must succeed):
          check_interfaces
          → check_holding                   — fail early if gripper clearly empty
          → arm_carry_pose                  — joint-space carry pose, head down
          → find_and_align_basket           — scan + base align until basket centred
          → estimate_and_check_ik           — depth-assisted drop pose; IK pre-check
          → move_above_basket               — cartesian to above_z
          → Fallback(wrist_refine_move,     — nudge laterally via wrist cam; OR
                     noop)                    skip if basket already centred
          → lower_to_release                — descend to release_z
          → open_and_release                — open gripper; wiggle if still held
          → lift_after_release              — raise to above_z
          → Fallback(verify_drop_primary,   — wrist/main cam verify cube gone; OR
                     verify_drop_retry)       re-descend and release once more

        All validation is sensor-based (effort, wrist cam, main cam).
        No operator interaction.

        Args:
            forward_offset_m: Positive drops farther forward.
            lateral_offset_m: Positive shifts drop left in base_link.
            basket_height_m: Approximate basket rim height above the floor.
            max_scan_steps: Rotate-and-detect attempts before giving up.
            require_grasp: Fail early if gripper is clearly empty.
            strict_verification: Uncertain post-drop verification counts as failure.
        """
        self._cancelled = False
        self._post_release_pose: dict[str, float] | None = None
        self._last_basket_range = None
        self._start_debug_run()

        ctx: dict = {
            "forward_offset_m": float(forward_offset_m),
            "lateral_offset_m": float(lateral_offset_m),
            "basket_height_m": float(basket_height_m),
            "max_scan_steps": max(1, int(max_scan_steps)),
            "require_grasp": bool(require_grasp),
            "strict_verification": bool(strict_verification),
            "result_message": None,
        }

        if self._debug_run_dir is not None:
            self._feedback(f"Debug snapshots: {self._debug_run_dir}")

        bt = Sequence([
            Action(lambda: self._bta_check_interfaces(ctx), "check_interfaces"),
            Action(lambda: self._bta_check_holding(ctx), "check_holding"),
            Action(lambda: self._bta_arm_carry_pose(ctx), "arm_carry_pose"),
            Action(lambda: self._bta_find_and_align_basket(ctx), "find_basket"),
            Action(lambda: self._bta_estimate_and_check_ik(ctx), "estimate_ik"),
            Action(lambda: self._bta_move_above_basket(ctx), "above_basket"),
            Fallback([
                Action(lambda: self._bta_wrist_refine_move(ctx), "wrist_refine"),
                Action(lambda: NodeResult.ok("no wrist refinement"), "noop"),
            ], "wrist_or_noop"),
            Action(lambda: self._bta_lower_to_release(ctx), "lower"),
            Action(lambda: self._bta_open_and_release(ctx), "open_release"),
            Action(lambda: self._bta_lift_after_release(ctx), "lift"),
            Fallback([
                Action(lambda: self._bta_verify_drop_primary(ctx), "verify_primary"),
                Action(lambda: self._bta_verify_drop_retry(ctx), "verify_retry"),
            ], "drop_verification"),
        ], "drop_cube_in_basket")

        result = bt.tick()
        if self._cancelled:
            return "Drop cube cancelled", SkillResult.CANCELLED
        msg = ctx.get("result_message") or result.detail
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    # ── BT action nodes ────────────────────────────────────────────────────

    def _bta_check_interfaces(self, ctx: dict) -> NodeResult:
        if not self._interfaces_ready():
            return NodeResult.fail("Required robot interfaces are not available")
        return NodeResult.ok("interfaces ready")

    def _bta_check_holding(self, ctx: dict) -> NodeResult:
        if not ctx["require_grasp"]:
            return NodeResult.ok("grasp check skipped")
        prev = self.wrist_image
        self._wait_for_fresh_image("wrist_image", prev, timeout_s=1.0)
        held, clear_empty, detail = self._holding_state()
        if clear_empty and not held:
            self._save_debug_snapshot("no_cube_held")
            return NodeResult.fail(f"NO_CUBE_HELD: ({detail})")
        return NodeResult.ok(f"cube held: {detail}")

    def _bta_arm_carry_pose(self, ctx: dict) -> NodeResult:
        self._feedback("Move arm to lifted carry pose")
        if not self._prepare_arm_for_basket_search():
            self._save_debug_snapshot("arm_init_failed")
            return NodeResult.fail("ARM_INIT_FAILED: Could not move arm to lifted carry pose")
        self._save_debug_snapshot("lifted_carry_pose")
        prev = self.main_image
        self.head.set_position(self.HEAD_FLOOR_DEG)
        time.sleep(0.6)
        self._wait_for_fresh_image("main_image", prev, timeout_s=1.0)
        self._save_debug_snapshot("fresh_main_before_basket_detection")
        return NodeResult.ok("arm carry pose ready")

    def _bta_find_and_align_basket(self, ctx: dict) -> NodeResult:
        self._feedback("Find basket")
        detection = self._find_and_align_basket(max_scan_steps=ctx["max_scan_steps"])
        if self._cancelled:
            ctx["result_message"] = "Drop cube cancelled"
            return NodeResult.fail("cancelled")
        if detection is None:
            self._save_debug_snapshot("basket_not_found")
            return NodeResult.fail("BASKET_NOT_FOUND: No basket detected")
        annotated = annotate_detection(self.main_image, detection)
        self._feedback(f"Basket detected: {detection.as_dict()}", annotated)
        self._save_debug_snapshot("basket_detected", basket_detection=detection)
        ctx["detection"] = detection
        return NodeResult.ok(f"basket found {detection.as_dict()}")

    def _bta_estimate_and_check_ik(self, ctx: dict) -> NodeResult:
        detection = ctx["detection"]
        depth_sample = self._basket_depth_sample(detection, timeout_s=0.35)
        band, range_detail = self._basket_range_band(detection, depth_sample)
        x, y, release_z = self._estimate_drop_pose(
            detection=detection,
            basket_height_m=ctx["basket_height_m"],
            forward_offset_m=ctx["forward_offset_m"],
            lateral_offset_m=ctx["lateral_offset_m"],
            depth_sample=depth_sample,
        )
        above_z = max(self.SAFE_Z, release_z + 0.075)
        self.logger.info(f"[DropCubeInBasket] pose x={x:.3f} y={y:.3f} release_z={release_z:.3f}")
        target_pose = {
            "x": x, "y": y, "release_z": release_z, "above_z": above_z,
            "wrist_pitch": self.PITCH_DOWN, "range_band": band,
            "range_detail": range_detail, "depth_sample": depth_sample,
        }
        self._save_debug_snapshot("estimated_drop_pose", basket_detection=detection, target_pose=target_pose)
        if not self._pose_is_reachable(x, y, above_z) or not self._pose_is_reachable(x, y, release_z):
            self._save_debug_snapshot("ik_failed", basket_detection=detection, target_pose=target_pose)
            return NodeResult.fail(f"IK_FAILED: unreachable x={x:.3f} y={y:.3f} z={release_z:.3f}")
        ctx.update({"x": x, "y": y, "release_z": release_z, "above_z": above_z, "target_pose": target_pose})
        return NodeResult.ok(f"IK ok x={x:.3f} y={y:.3f} z={release_z:.3f}")

    def _bta_move_above_basket(self, ctx: dict) -> NodeResult:
        self._feedback("Move arm above basket")
        x, y, above_z = ctx["x"], ctx["y"], ctx["above_z"]
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        if not self.manipulation.move_to_cartesian_pose(
            x=x, y=y, z=above_z,
            roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
            duration=2.0, blocking=True,
        ):
            self._save_debug_snapshot("move_above_basket_failed", basket_detection=detection, target_pose=target_pose)
            return NodeResult.fail("MOVE_FAILED: Could not move above basket")
        self._save_debug_snapshot("above_basket", basket_detection=detection, target_pose=target_pose)
        return NodeResult.ok(f"above basket z={above_z:.3f}")

    def _bta_wrist_refine_move(self, ctx: dict) -> NodeResult:
        x, y = ctx["x"], ctx["y"]
        release_z, above_z = ctx["release_z"], ctx["above_z"]
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        rx, ry, refined_pose = self._refine_drop_pose_from_wrist(
            x=x, y=y, release_z=release_z, above_z=above_z,
            target_pose=target_pose, basket_detection=detection,
        )
        if (rx, ry) == (x, y):
            return NodeResult.ok("wrist refine: no adjustment needed")
        self._feedback("Refine drop pose from wrist basket view")
        if not self.manipulation.move_to_cartesian_pose(
            x=rx, y=ry, z=above_z,
            roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
            duration=1.0, blocking=True,
        ):
            self._save_debug_snapshot("wrist_refine_move_failed", basket_detection=detection, target_pose=refined_pose)
            return NodeResult.fail("MOVE_FAILED: wrist-refined move failed")
        ctx["x"], ctx["y"], ctx["target_pose"] = rx, ry, refined_pose
        self._save_debug_snapshot("above_basket_wrist_refined", basket_detection=detection, target_pose=refined_pose)
        return NodeResult.ok(f"wrist refined to x={rx:.3f} y={ry:.3f}")

    def _bta_lower_to_release(self, ctx: dict) -> NodeResult:
        self._feedback("Lower slightly")
        x, y, release_z = ctx["x"], ctx["y"], ctx["release_z"]
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        if not self.manipulation.move_to_cartesian_pose(
            x=x, y=y, z=release_z,
            roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
            duration=1.0, blocking=True,
        ):
            self._save_debug_snapshot("lower_to_release_failed", basket_detection=detection, target_pose=target_pose)
            return NodeResult.fail("MOVE_FAILED: Could not lower to release height")
        self._save_debug_snapshot("at_release_height_before_open", basket_detection=detection, target_pose=target_pose)
        return NodeResult.ok(f"at release z={release_z:.3f}")

    def _bta_open_and_release(self, ctx: dict) -> NodeResult:
        self._feedback("Open gripper")
        x, y, release_z, above_z = ctx["x"], ctx["y"], ctx["release_z"], ctx["above_z"]
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        opened = self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=0.7, blocking=True)
        opened = self.manipulation.move_to_cartesian_pose(
            x=x, y=y, z=release_z,
            roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
            duration=0.7, blocking=True, gripper_position=self.GRIPPER_OPEN_POSITION,
        ) or opened
        if not opened:
            self._save_debug_snapshot("gripper_open_failed", basket_detection=detection, target_pose=target_pose)
            return NodeResult.fail("GRIPPER_FAILED: Gripper open failed")
        held_after, _, open_detail = self._holding_state()
        if held_after:
            self._feedback(f"Still held after open — retrying: {open_detail}")
            self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=1.0, blocking=True)
            self.manipulation.move_to_cartesian_pose(
                x=x, y=y, z=release_z,
                roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
                duration=0.8, blocking=True, gripper_position=self.GRIPPER_OPEN_POSITION,
            )
            self._save_debug_snapshot("after_open_retry", basket_detection=detection, target_pose=target_pose)
            held_retry, _, retry_detail = self._holding_state()
            if held_retry:
                self._feedback(f"Release wiggle: {retry_detail}")
                self._release_wiggle_over_basket(
                    x=x, y=y, release_z=release_z, above_z=above_z,
                    basket_detection=detection, target_pose=target_pose,
                )
        self._feedback("Wait for cube to drop")
        time.sleep(0.9)
        self._save_debug_snapshot("after_open_wait", basket_detection=detection, target_pose=target_pose)
        return NodeResult.ok("gripper opened")

    def _bta_lift_after_release(self, ctx: dict) -> NodeResult:
        self._feedback("Lift arm")
        x, y, above_z = ctx["x"], ctx["y"], ctx["above_z"]
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        lift_pose = self._post_release_pose or {"x": x, "y": y, "z": above_z}
        if not self.manipulation.move_to_cartesian_pose(
            x=lift_pose["x"], y=lift_pose["y"], z=lift_pose["z"],
            roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
            duration=1.2, blocking=True, gripper_position=self.GRIPPER_OPEN_POSITION,
        ):
            self._save_debug_snapshot("lift_after_release_failed", basket_detection=detection, target_pose=target_pose)
            return NodeResult.fail("MOVE_FAILED: Lift after release failed")
        self._save_debug_snapshot("after_release_lift", basket_detection=detection, target_pose=target_pose)
        return NodeResult.ok(f"lifted to z={lift_pose['z']:.3f}")

    def _bta_verify_drop_primary(self, ctx: dict) -> NodeResult:
        self._feedback("Check whether cube left gripper and is in basket area")
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        strict = ctx["strict_verification"]
        verified, clear_still_held, detail = self._verify_drop()
        self._save_debug_snapshot("verify_drop", basket_detection=detection, target_pose=target_pose)
        if verified:
            ctx["result_message"] = f"DROP_SUCCESS: Cube released into basket area ({detail})"
            return NodeResult.ok(ctx["result_message"])
        if clear_still_held:
            # Signal retry node
            ctx["verify_still_held"] = True
            ctx["verify_detail"] = detail
            return NodeResult.fail(f"cube still held: {detail}")
        if strict:
            ctx["result_message"] = f"DROP_UNCERTAIN: Could not verify cube in basket ({detail})"
            return NodeResult.fail(ctx["result_message"])
        ctx["result_message"] = f"DROP_SUCCESS_UNCERTAIN: motion completed, verification uncertain ({detail})"
        return NodeResult.ok(ctx["result_message"])

    def _bta_verify_drop_retry(self, ctx: dict) -> NodeResult:
        """Only runs when _bta_verify_drop_primary found the cube still held."""
        x, y = ctx["x"], ctx["y"]
        release_z, above_z = ctx["release_z"], ctx["above_z"]
        detection, target_pose = ctx["detection"], ctx["target_pose"]
        strict = ctx["strict_verification"]
        first_detail = ctx.get("verify_detail", "")
        self._feedback(f"Cube still appears held; retry release: {first_detail}")
        if self.manipulation.move_to_cartesian_pose(
            x=x, y=y, z=release_z,
            roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
            duration=1.0, blocking=True, gripper_position=self.GRIPPER_OPEN_POSITION,
        ):
            self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=0.8, blocking=True)
            self._release_wiggle_over_basket(
                x=x, y=y, release_z=release_z, above_z=above_z,
                basket_detection=detection, target_pose=target_pose,
            )
            time.sleep(0.7)
            self._save_debug_snapshot("after_verify_release_retry", basket_detection=detection, target_pose=target_pose)
            retry_lift = self._post_release_pose or {"x": x, "y": y, "z": above_z}
            self.manipulation.move_to_cartesian_pose(
                x=retry_lift["x"], y=retry_lift["y"], z=retry_lift["z"],
                roll=self.ROLL, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER,
                duration=1.2, blocking=True, gripper_position=self.GRIPPER_OPEN_POSITION,
            )
            self._save_debug_snapshot("after_verify_release_retry_lift", basket_detection=detection, target_pose=target_pose)
        verified, clear_still_held, detail = self._verify_drop()
        self._save_debug_snapshot("verify_drop_after_release_retry", basket_detection=detection, target_pose=target_pose)
        combined = f"{first_detail}; retry={detail}"
        if verified:
            ctx["result_message"] = f"DROP_SUCCESS: Cube released after retry ({combined})"
            return NodeResult.ok(ctx["result_message"])
        if clear_still_held:
            ctx["result_message"] = f"DROP_VERIFY_FAILED: Cube may still be in gripper ({combined})"
            return NodeResult.fail(ctx["result_message"])
        if strict:
            ctx["result_message"] = f"DROP_UNCERTAIN: Could not verify cube in basket ({combined})"
            return NodeResult.fail(ctx["result_message"])
        ctx["result_message"] = f"DROP_SUCCESS_UNCERTAIN: motion completed, verification uncertain ({combined})"
        return NodeResult.ok(ctx["result_message"])

    def cancel(self):
        self._cancelled = True
        self._stop_base()
        return "Drop cube cancelled"

    def _interfaces_ready(self) -> bool:
        return self.manipulation is not None and self.mobility is not None and self.head is not None

    def _feedback(self, message: str, image_b64: str | None = None):
        self.logger.info(f"[DropCubeInBasket] {message}")
        self._send_feedback(message, image_b64)

    def _wait_for_fresh_image(self, attr_name: str, previous_b64: str | None, timeout_s: float = 1.0) -> str | None:
        deadline = time.time() + timeout_s
        latest = getattr(self, attr_name, None)
        while time.time() < deadline:
            latest = getattr(self, attr_name, None)
            if latest and (previous_b64 is None or latest != previous_b64):
                return latest
            time.sleep(0.05)
        if latest:
            self.logger.warning(f"[DropCubeInBasket] using latest {attr_name}; frame did not visibly change before timeout")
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
            self.logger.warning(f"[DropCubeInBasket] could not create debug directory: {exc}")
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
                import shutil

                shutil.rmtree(old_run, ignore_errors=True)
        except Exception as exc:
            self.logger.warning(f"[DropCubeInBasket] debug cleanup failed: {exc}")

    def _save_debug_snapshot(
        self,
        stage: str,
        basket_detection: VisionDetection | None = None,
        target_pose: dict[str, float] | None = None,
    ) -> Path | None:
        if self._debug_run_dir is None:
            return None
        try:
            self._debug_snapshot_index += 1
            safe_stage = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stage.lower())
            prefix = f"{self._debug_snapshot_index:02d}_{safe_stage[:48]}"
            current_basket = detect_basket(self.main_image)
            current_wrist_cube = detect_cube(self.wrist_image)
            current_wrist_basket = self._detect_wrist_basket()
            images = {
                "main": self._write_b64_image(f"{prefix}_main.jpg", self.main_image),
                "wrist": self._write_b64_image(f"{prefix}_wrist.jpg", self.wrist_image),
                "main_basket_detected": self._write_b64_image(
                    f"{prefix}_main_basket_detected.jpg",
                    annotate_detection(self.main_image, current_basket),
                ),
                "wrist_cube_detected": self._write_b64_image(
                    f"{prefix}_wrist_cube_detected.jpg",
                    annotate_detection(self.wrist_image, current_wrist_cube),
                ),
                "wrist_basket_detected": self._write_b64_image(
                    f"{prefix}_wrist_basket_detected.jpg",
                    annotate_detection(self.wrist_image, current_wrist_basket),
                ),
            }
            metadata = {
                "stage": stage,
                "timestamp": time.time(),
                "target_basket_detection": basket_detection.as_dict() if basket_detection else None,
                "current_basket_detection": current_basket.as_dict() if current_basket else None,
                "current_wrist_cube_detection": current_wrist_cube.as_dict() if current_wrist_cube else None,
                "current_wrist_basket_detection": current_wrist_basket.as_dict() if current_wrist_basket else None,
                "target_pose": target_pose,
                "last_basket_range": self._last_basket_range,
                "images": {name: str(path) for name, path in images.items() if path is not None},
                "arm_state": self._arm_state_snapshot(),
            }
            metadata_path = self._debug_run_dir / f"{prefix}.json"
            metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
            self.logger.info(f"[DropCubeInBasket] saved debug snapshot {metadata_path}")
            return metadata_path
        except Exception as exc:
            self.logger.warning(f"[DropCubeInBasket] failed to save debug snapshot '{stage}': {exc}")
            return None

    def _write_b64_image(self, filename: str, image_b64: str | None) -> Path | None:
        if self._debug_run_dir is None or not image_b64:
            return None
        try:
            path = self._debug_run_dir / filename
            path.write_bytes(base64.b64decode(image_b64))
            return path
        except Exception as exc:
            self.logger.warning(f"[DropCubeInBasket] failed to write debug image {filename}: {exc}")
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

    def _find_and_align_basket(self, max_scan_steps: int) -> VisionDetection | None:
        detection = None
        scans = 0
        align_steps = 0
        max_align_steps = max(max_scan_steps + 6, max_scan_steps * 2)

        while scans < max_scan_steps and not self._cancelled:
            previous_main = self.main_image
            self._wait_for_fresh_image("main_image", previous_main, timeout_s=0.45)
            detection = detect_basket(self.main_image)
            if detection is None or detection.confidence < 0.34:
                front_depth = self._front_depth_sample(timeout_s=0.20)
                if self._front_depth_is_too_close(front_depth):
                    self._last_basket_range = {
                        "band": self.RANGE_TOO_CLOSE,
                        "detail": "basket not visible; front depth is inside close limit",
                        "front_depth": front_depth,
                    }
                    self._feedback(f"Basket too close for vision; backing up with depth sample {front_depth}")
                    self._save_debug_snapshot(f"scan_{scans + 1}_depth_too_close_back_up")
                    self._drive_backward(duration=0.45, speed=0.055)
                    time.sleep(0.30)
                    align_steps += 1
                    if align_steps >= max_align_steps:
                        break
                    continue
                self._feedback(f"Find basket: scan direction {scans + 1}/{max_scan_steps}")
                self._save_debug_snapshot(f"scan_{scans + 1}_basket_not_visible")
                self._turn_base(angular_z=0.35, duration=0.75)
                scans += 1
                time.sleep(0.35)
                continue

            annotated = annotate_detection(self.main_image, detection)
            self._feedback(f"Fresh basket candidate: {detection.as_dict()}", annotated)
            self._save_debug_snapshot(f"scan_{scans + 1}_basket_candidate", basket_detection=detection)
            centered = abs(detection.x_error) <= self.CENTER_TOLERANCE
            depth_sample = self._basket_depth_sample(detection, timeout_s=0.22)
            range_band, range_detail = self._basket_range_band(detection, depth_sample)
            self._last_basket_range = {
                "band": range_band,
                "detail": range_detail,
                "depth_sample": depth_sample,
                "detection": detection.as_dict(),
            }
            within_arm_lateral_reach = (
                detection.source == "opencv:wood"
                and range_band == self.RANGE_GOOD_STANDOFF
                and abs(detection.x_error) <= self.ARM_LATERAL_ACCEPT_TOLERANCE
                and not self._basket_detection_clipped(detection)
            )
            if range_band == self.RANGE_GOOD_STANDOFF and centered:
                self._feedback(f"Basket range {range_band}: {range_detail}")
                return detection

            if range_band == self.RANGE_TOO_CLOSE:
                self._feedback(f"Basket range {range_band}: {range_detail}; backing up")
                self._save_debug_snapshot(f"scan_{scans + 1}_back_up_from_basket", basket_detection=detection)
                self._drive_backward(duration=0.30, speed=0.045)
                time.sleep(0.30)
            elif not centered:
                angle = -max(-self.MAX_ROTATE_STEP_RAD, min(self.MAX_ROTATE_STEP_RAD, detection.x_error * self.ROTATE_GAIN_RAD))
                self._feedback(f"Align base to basket: x_error={detection.x_error:.2f}, rotate={angle:.2f}rad")
                self._save_debug_snapshot(f"scan_{scans + 1}_align_base_to_basket", basket_detection=detection)
                self._turn_base(angular_z=0.35 if angle > 0 else -0.35, duration=min(0.8, abs(angle) / 0.35 + 0.15))
                time.sleep(0.35)
            elif range_band == self.RANGE_TOO_FAR:
                self._feedback(f"Basket range {range_band}: {range_detail}; moving forward slowly")
                self._save_debug_snapshot(f"scan_{scans + 1}_approach_basket", basket_detection=detection)
                self._drive_forward(duration=0.35, speed=0.040)
                time.sleep(0.30)
            elif within_arm_lateral_reach:
                self._feedback(
                    f"Basket is in range but not centered enough: x_error={detection.x_error:.2f}; realigning"
                )
                self._save_debug_snapshot(f"scan_{scans + 1}_realign_basket", basket_detection=detection)
                angle = -max(-self.MAX_ROTATE_STEP_RAD, min(self.MAX_ROTATE_STEP_RAD, detection.x_error * self.ROTATE_GAIN_RAD))
                self._turn_base(angular_z=0.30 if angle > 0 else -0.30, duration=min(0.6, abs(angle) / 0.30 + 0.12))
                time.sleep(0.30)

            align_steps += 1
            if align_steps >= max_align_steps:
                break

        return None

    def _estimate_drop_pose(
        self,
        detection: VisionDetection,
        basket_height_m: float,
        forward_offset_m: float,
        lateral_offset_m: float,
        depth_sample: dict[str, float | str] | None = None,
    ) -> tuple[float, float, float]:
        apparent_size = max(detection.width, detection.height)
        x = self.DROP_X_NEUTRAL
        if depth_sample is not None and depth_sample.get("median_m") is not None:
            depth_m = float(depth_sample["median_m"])
            target_depth = (self.GOOD_DEPTH_MIN_M + self.GOOD_DEPTH_MAX_M) * 0.5
            x += max(-0.015, min(0.015, (depth_m - target_depth) * 0.16))
        else:
            x += max(-0.014, min(0.014, (0.360 - apparent_size) * 0.07))
        x += forward_offset_m
        x = max(self.DROP_X_MIN, min(self.DROP_X_MAX, x))

        effective_x_center = detection.x_center
        if detection.source == "opencv:wood":
            left = detection.x_center - detection.width / 2.0
            right = detection.x_center + detection.width / 2.0
            if right >= 0.97 and detection.width >= 0.25:
                effective_x_center += detection.width * 0.18
            elif left <= 0.03 and detection.width >= 0.20:
                effective_x_center -= detection.width * 0.08

        y = (0.5 - effective_x_center) * 0.36 + lateral_offset_m
        y = max(-0.160, min(0.160, y))

        if basket_height_m <= 0.03:
            basket_height_m = self.DEFAULT_BASKET_HEIGHT_M
        basket_height_m = max(0.04, min(0.16, basket_height_m))
        release_z = basket_height_m + 0.065
        release_z = max(self.MIN_RELEASE_Z, min(self.MAX_RELEASE_Z, release_z))
        return x, y, release_z

    def _refine_drop_pose_from_wrist(
        self,
        x: float,
        y: float,
        release_z: float,
        above_z: float,
        target_pose: dict[str, object],
        basket_detection: VisionDetection | None = None,
    ) -> tuple[float, float, dict[str, object]]:
        wrist_basket = self._detect_wrist_basket()
        if wrist_basket is None or wrist_basket.confidence < 0.30:
            return x, y, target_pose

        dx = (self.WRIST_BASKET_TARGET_Y - wrist_basket.y_center) * self.WRIST_REFINE_X_GAIN_M
        dy = (self.WRIST_BASKET_TARGET_X - wrist_basket.x_center) * self.WRIST_REFINE_Y_GAIN_M
        dx = max(-self.WRIST_REFINE_MAX_X_M, min(self.WRIST_REFINE_MAX_X_M, dx))
        dy = max(-self.WRIST_REFINE_MAX_Y_M, min(self.WRIST_REFINE_MAX_Y_M, dy))
        refined_x = max(self.DROP_X_MIN, min(self.DROP_X_MAX, x + dx))
        refined_y = max(-0.160, min(0.160, y + dy))
        if abs(refined_x - x) < 0.006 and abs(refined_y - y) < 0.006:
            return x, y, target_pose
        if not self._pose_is_reachable(refined_x, refined_y, above_z) or not self._pose_is_reachable(refined_x, refined_y, release_z):
            self.logger.warning(
                "[DropCubeInBasket] wrist-refined pose unreachable "
                f"x={refined_x:.3f}, y={refined_y:.3f}, z={release_z:.3f}"
            )
            return x, y, target_pose

        refined_target_pose = dict(target_pose)
        refined_target_pose["x"] = refined_x
        refined_target_pose["y"] = refined_y
        refined_target_pose["wrist_refinement"] = {
            "basket": wrist_basket.as_dict(),
            "dx": round(refined_x - x, 3),
            "dy": round(refined_y - y, 3),
            "target_x": self.WRIST_BASKET_TARGET_X,
            "target_y": self.WRIST_BASKET_TARGET_Y,
        }
        self.logger.info(
            "[DropCubeInBasket] wrist refinement "
            f"basket={wrist_basket.as_dict()} dx={refined_x - x:.3f} dy={refined_y - y:.3f}"
        )
        self._save_debug_snapshot("wrist_refine_estimate", basket_detection=basket_detection, target_pose=refined_target_pose)
        return refined_x, refined_y, refined_target_pose

    def _detect_wrist_basket(self) -> VisionDetection | None:
        cv2 = getattr(_cube_vision, "cv2", None)
        np = getattr(_cube_vision, "np", None)
        if cv2 is None or np is None:
            return None
        image = _cube_vision.decode_b64_image(self.wrist_image)
        if image is None:
            return None
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([5, 45, 80]), np.array([42, 230, 255]))
        # Ignore the gripper body and close small colored cubes into much
        # smaller blobs than the basket's connected wood frame.
        mask[int(h * 0.68) :, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: tuple[float, VisionDetection] | None = None
        for contour in contours:
            area_px = cv2.contourArea(contour)
            if area_px < w * h * 0.006:
                continue
            x0, y0, bw, bh = cv2.boundingRect(contour)
            if bw <= 0 or bh <= 0:
                continue
            width = bw / float(w)
            height = bh / float(h)
            if width < 0.12 or height < 0.08 or width > 0.70 or height > 0.65:
                continue
            x_center = (x0 + bw / 2.0) / float(w)
            y_center = (y0 + bh / 2.0) / float(h)
            if y_center > 0.66:
                continue
            aspect = bw / float(bh)
            if aspect < 0.35 or aspect > 4.2:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area <= 0:
                continue
            solidity = min(1.0, area_px / hull_area)
            hsv_patch = hsv[y0 : y0 + bh, x0 : x0 + bw]
            raw_wood = (
                (hsv_patch[:, :, 0] >= 5)
                & (hsv_patch[:, :, 0] <= 42)
                & (hsv_patch[:, :, 1] >= 45)
                & (hsv_patch[:, :, 1] <= 230)
                & (hsv_patch[:, :, 2] >= 80)
            )
            raw_wood_ratio = float(np.count_nonzero(raw_wood)) / max(1, bw * bh)
            if raw_wood_ratio < 0.12:
                continue
            size_score = min(1.0, area_px / float(w * h * 0.10))
            center_score = 1.0 - min(1.0, abs(x_center - 0.5) * 1.3)
            top_score = 1.0 - min(1.0, max(0.0, y_center - 0.50) / 0.18)
            score = 0.34 * size_score + 0.28 * solidity + 0.20 * raw_wood_ratio + 0.10 * center_score + 0.08 * top_score
            detection = VisionDetection(
                label="basket",
                confidence=float(max(0.0, min(0.90, score))),
                x_center=float(x_center),
                y_center=float(y_center),
                width=float(width),
                height=float(height),
                source="opencv:wrist_wood",
            )
            if best is None or score > best[0]:
                best = (score, detection)
        return best[1] if best else None

    def _basket_range_band(
        self,
        detection: VisionDetection,
        depth_sample: dict[str, float | str] | None,
    ) -> tuple[str, str]:
        apparent_size = max(detection.width, detection.height)
        median_depth = self._depth_value(depth_sample, "median_m")
        p20_depth = self._depth_value(depth_sample, "p20_m")
        clipped = self._basket_detection_clipped(detection)
        image_good = (
            not clipped
            and apparent_size >= self.GOOD_STANDOFF_MIN_SIZE
            and detection.y_center >= self.GOOD_STANDOFF_MIN_Y
        )

        if median_depth is not None:
            if median_depth <= self.TOO_CLOSE_DEPTH_M or (
                p20_depth is not None
                and p20_depth <= self.TOO_CLOSE_P20_DEPTH_M
                and apparent_size >= self.GOOD_STANDOFF_MIN_SIZE
                and detection.y_center >= self.GOOD_STANDOFF_MIN_Y
            ):
                return (
                    self.RANGE_TOO_CLOSE,
                    f"depth median={median_depth:.3f}m p20={p20_depth}",
                )
            if image_good:
                return (
                    self.RANGE_GOOD_STANDOFF,
                    f"image/depth good: depth median={median_depth:.3f}m, size={apparent_size:.3f}, y={detection.y_center:.3f}",
                )
            if (
                self.GOOD_DEPTH_MIN_M <= median_depth <= self.GOOD_DEPTH_MAX_M
                and not clipped
                and apparent_size >= self.GOOD_STANDOFF_MIN_SIZE - 0.010
                and detection.y_center >= self.GOOD_STANDOFF_MIN_Y - 0.015
            ):
                return (
                    self.RANGE_GOOD_STANDOFF,
                    f"depth median={median_depth:.3f}m, size={apparent_size:.3f}, y={detection.y_center:.3f}",
                )
            if median_depth > self.GOOD_DEPTH_MAX_M:
                return (
                    self.RANGE_TOO_FAR,
                    f"depth median={median_depth:.3f}m > {self.GOOD_DEPTH_MAX_M:.2f}m",
                )

        image_too_close = apparent_size >= self.TOO_CLOSE_SIZE or (
            not clipped
            and apparent_size >= self.GOOD_STANDOFF_MIN_SIZE + 0.055
            and detection.y_center >= self.TOO_CLOSE_Y
        )
        if image_too_close:
            return (
                self.RANGE_TOO_CLOSE,
                f"image size={apparent_size:.3f}, y={detection.y_center:.3f}",
            )
        if image_good:
            return (
                self.RANGE_GOOD_STANDOFF,
                f"image size={apparent_size:.3f}, y={detection.y_center:.3f}",
            )
        return (
            self.RANGE_TOO_FAR,
            f"image size={apparent_size:.3f}, y={detection.y_center:.3f}",
        )

    def _depth_value(self, sample: dict[str, float | str] | None, key: str) -> float | None:
        if sample is None:
            return None
        value = sample.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
        return None

    def _basket_detection_clipped(self, detection: VisionDetection) -> bool:
        left = detection.x_center - detection.width / 2.0
        right = detection.x_center + detection.width / 2.0
        return left <= 0.025 or right >= 0.975

    def _front_depth_is_too_close(self, sample: dict[str, float | str] | None) -> bool:
        median_depth = self._depth_value(sample, "median_m")
        p20_depth = self._depth_value(sample, "p20_m")
        valid_ratio = self._depth_value(sample, "valid_ratio")
        if median_depth is None or valid_ratio is None or valid_ratio < 0.06:
            return False
        return median_depth <= self.TOO_CLOSE_DEPTH_M or (
            p20_depth is not None and p20_depth <= self.TOO_CLOSE_P20_DEPTH_M
        )

    def _basket_depth_sample(
        self,
        detection: VisionDetection,
        timeout_s: float = 0.25,
    ) -> dict[str, float | str] | None:
        left = detection.x_center - detection.width * 0.38
        right = detection.x_center + detection.width * 0.38
        top = detection.y_center - detection.height * 0.10
        bottom = detection.y_center + detection.height * 0.45
        return self._depth_sample_roi(left, top, right, bottom, timeout_s=timeout_s)

    def _front_depth_sample(self, timeout_s: float = 0.20) -> dict[str, float | str] | None:
        return self._depth_sample_roi(0.36, 0.55, 0.64, 0.84, timeout_s=timeout_s)

    def _depth_sample_roi(
        self,
        left: float,
        top: float,
        right: float,
        bottom: float,
        timeout_s: float,
    ) -> dict[str, float | str] | None:
        depth = self._latest_depth_array_m(timeout_s=timeout_s)
        np = getattr(_cube_vision, "np", None)
        if depth is None or np is None:
            return None
        h, w = depth.shape[:2]
        x1 = max(0, min(w - 1, int(left * w)))
        x2 = max(x1 + 1, min(w, int(right * w)))
        y1 = max(0, min(h - 1, int(top * h)))
        y2 = max(y1 + 1, min(h, int(bottom * h)))
        roi = depth[y1:y2, x1:x2]
        valid_mask = np.isfinite(roi) & (roi > 0.12) & (roi < 3.0)
        valid = roi[valid_mask]
        valid_ratio = float(valid.size) / float(max(1, roi.size))
        if valid.size < 12 or valid_ratio < 0.025:
            return {
                "topic": self._depth_topic or "",
                "valid_ratio": round(valid_ratio, 3),
                "median_m": None,
                "p20_m": None,
            }
        return {
            "topic": self._depth_topic or "",
            "valid_ratio": round(valid_ratio, 3),
            "median_m": round(float(np.median(valid)), 3),
            "p20_m": round(float(np.percentile(valid, 20)), 3),
        }

    def _latest_depth_array_m(self, timeout_s: float) -> object | None:
        if not self._ensure_depth_subscription():
            return None
        msg = self._wait_for_depth_msg(timeout_s=timeout_s)
        if msg is None:
            return None
        return self._depth_msg_to_array_m(msg)

    def _ensure_depth_subscription(self) -> bool:
        if self._depth_sub is not None:
            return True
        if rclpy is None or Image is None or QoSProfile is None or ReliabilityPolicy is None or HistoryPolicy is None:
            return False
        if not rclpy.ok():
            return False
        try:
            self._depth_node = rclpy.create_node(f"drop_cube_depth_sampler_{id(self):x}")
            self._depth_topic = self._select_depth_topic()
            qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self._depth_sub = self._depth_node.create_subscription(
                Image,
                self._depth_topic,
                self._on_depth_image,
                qos,
            )
            self.logger.info(f"[DropCubeInBasket] using depth topic {self._depth_topic}")
            return True
        except Exception as exc:
            self.logger.warning(f"[DropCubeInBasket] depth subscription unavailable: {exc}")
            self._depth_node = None
            self._depth_sub = None
            self._depth_topic = None
            return False

    def _select_depth_topic(self) -> str:
        if self._depth_node is None:
            return self.DEPTH_TOPIC_CANDIDATES[0]
        try:
            topics = {name: types for name, types in self._depth_node.get_topic_names_and_types()}
            for candidate in self.DEPTH_TOPIC_CANDIDATES:
                if "sensor_msgs/msg/Image" in topics.get(candidate, []):
                    return candidate
        except Exception:
            pass
        return self.DEPTH_TOPIC_CANDIDATES[0]

    def _on_depth_image(self, msg):
        self._latest_depth_msg = msg

    def _wait_for_depth_msg(self, timeout_s: float):
        if self._depth_node is None or rclpy is None:
            return self._latest_depth_msg
        previous = self._latest_depth_msg
        deadline = time.time() + max(0.0, timeout_s)
        while time.time() < deadline and not self._cancelled:
            try:
                rclpy.spin_once(self._depth_node, timeout_sec=0.03)
            except Exception as exc:
                self.logger.warning(f"[DropCubeInBasket] depth spin failed: {exc}")
                break
            if self._latest_depth_msg is not None and self._latest_depth_msg is not previous:
                return self._latest_depth_msg
        return self._latest_depth_msg

    def _depth_msg_to_array_m(self, msg):
        np = getattr(_cube_vision, "np", None)
        if np is None or msg is None:
            return None
        encoding = str(getattr(msg, "encoding", "")).lower()
        if encoding in ("16uc1", "mono16"):
            dtype = np.uint16
            scale = 0.001
        elif encoding == "16sc1":
            dtype = np.int16
            scale = 0.001
        elif encoding in ("32fc1", "mono32"):
            dtype = np.float32
            scale = 1.0
        elif encoding == "32sc1":
            dtype = np.int32
            scale = 0.001
        else:
            self.logger.warning(f"[DropCubeInBasket] unsupported depth encoding {encoding}")
            return None

        try:
            itemsize = np.dtype(dtype).itemsize
            row_elems = max(int(msg.width), int(msg.step) // itemsize)
            raw = np.frombuffer(msg.data, dtype=dtype)
            needed = int(msg.height) * row_elems
            if raw.size < needed:
                return None
            array = raw[:needed].reshape((int(msg.height), row_elems))[:, : int(msg.width)]
            meters = array.astype(np.float32) * scale
            if encoding in ("32fc1", "mono32") and float(np.nanmedian(meters)) > 20.0:
                meters *= 0.001
            meters[~np.isfinite(meters)] = 0.0
            return meters
        except Exception as exc:
            self.logger.warning(f"[DropCubeInBasket] failed to decode depth image: {exc}")
            return None

    def _pose_is_reachable(
        self,
        x: float,
        y: float,
        z: float,
        pitch: float | None = None,
        yaw: float | None = None,
    ) -> bool:
        joints = self.manipulation.solve_ik(
            x=x,
            y=y,
            z=z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN if pitch is None else pitch,
            yaw=self.YAW_CENTER if yaw is None else yaw,
            timeout=1.5,
        )
        return bool(joints)

    def _release_wiggle_over_basket(
        self,
        x: float,
        y: float,
        release_z: float,
        above_z: float,
        basket_detection: VisionDetection | None = None,
        target_pose: dict[str, float] | None = None,
    ) -> bool:
        moved = False
        surface_strip_used = False
        previous_wrist = self.wrist_image
        for index, (dx, dy, dz, pitch, yaw) in enumerate(self.RELEASE_WIGGLE_STEPS, start=1):
            tx = max(0.16, min(0.38, x + dx))
            ty = max(-0.17, min(0.17, y + dy))
            tz = max(self.MIN_RELEASE_Z, min(above_z, release_z + dz))
            if not self._pose_is_reachable(tx, ty, tz, pitch=pitch, yaw=yaw):
                self.logger.warning(
                    f"[DropCubeInBasket] skipping unreachable release wiggle pose x={tx:.3f}, y={ty:.3f}, z={tz:.3f}, pitch={pitch:.2f}, yaw={yaw:.2f}"
                )
                continue
            if not self.manipulation.move_to_cartesian_pose(
                x=tx,
                y=ty,
                z=tz,
                roll=self.ROLL,
                pitch=pitch,
                yaw=yaw,
                duration=0.75,
                blocking=True,
                gripper_position=self.GRIPPER_OPEN_POSITION,
            ):
                continue
            moved = True
            self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=0.35, blocking=True)
            self._wait_for_fresh_image("wrist_image", previous_wrist, timeout_s=0.45)
            previous_wrist = self.wrist_image
            self._save_debug_snapshot(
                f"release_wiggle_step_{index}",
                basket_detection=basket_detection,
                target_pose=target_pose,
            )
            held, _, detail = self._holding_state()
            if not held:
                self._feedback(f"Release wiggle cleared held-cube evidence: {detail}")
                break
        else:
            held, _, detail = self._holding_state()
            if held:
                self._feedback(f"Surface strip release because cube is still trapped: {detail}")
                surface_strip_used = self._surface_strip_release(
                    x=x,
                    y=y,
                    release_z=release_z,
                    above_z=above_z,
                    basket_detection=basket_detection,
                    target_pose=target_pose,
                )

        if surface_strip_used:
            self._retreat_after_surface_strip(
                x=x,
                y=y,
                above_z=above_z,
                basket_detection=basket_detection,
                target_pose=target_pose,
            )
            return moved or surface_strip_used

        if self._pose_is_reachable(x, y, release_z, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER):
            self.manipulation.move_to_cartesian_pose(
                x=x,
                y=y,
                z=release_z,
                roll=self.ROLL,
                pitch=self.PITCH_DOWN,
                yaw=self.YAW_CENTER,
                duration=0.65,
                blocking=True,
                gripper_position=self.GRIPPER_OPEN_POSITION,
            )
        return moved

    def _retreat_after_surface_strip(
        self,
        x: float,
        y: float,
        above_z: float,
        basket_detection: VisionDetection | None = None,
        target_pose: dict[str, float] | None = None,
    ) -> bool:
        retreat_x = max(0.16, min(0.38, x - 0.10))
        lateral_away = 0.10 if y <= 0.0 else -0.10
        retreat_y = max(-0.17, min(0.17, y + lateral_away))
        if not self._pose_is_reachable(retreat_x, retreat_y, above_z, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER):
            retreat_x = max(0.16, min(0.38, x - 0.06))
            retreat_y = max(-0.17, min(0.17, y + lateral_away * 0.6))
            if not self._pose_is_reachable(retreat_x, retreat_y, above_z, pitch=self.PITCH_DOWN, yaw=self.YAW_CENTER):
                self.logger.warning("[DropCubeInBasket] no reachable post-strip retreat pose")
                return False

        if not self.manipulation.move_to_cartesian_pose(
            x=retreat_x,
            y=retreat_y,
            z=above_z,
            roll=self.ROLL,
            pitch=self.PITCH_DOWN,
            yaw=self.YAW_CENTER,
            duration=1.0,
            blocking=True,
            gripper_position=self.GRIPPER_OPEN_POSITION,
        ):
            return False
        self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=0.4, blocking=True)
        self._post_release_pose = {"x": retreat_x, "y": retreat_y, "z": above_z}
        time.sleep(0.25)
        self._save_debug_snapshot(
            "surface_strip_retreat",
            basket_detection=basket_detection,
            target_pose=target_pose,
        )
        held, _, detail = self._holding_state()
        if not held:
            self._feedback(f"Post-strip retreat cleared held-cube evidence: {detail}")
        return True

    def _surface_strip_release(
        self,
        x: float,
        y: float,
        release_z: float,
        above_z: float,
        basket_detection: VisionDetection | None = None,
        target_pose: dict[str, float] | None = None,
    ) -> bool:
        moved = False
        strip_z = max(0.035, min(self.SURFACE_STRIP_Z, release_z - 0.030))
        previous_wrist = self.wrist_image
        for index, (dx, dy, dz, pitch, yaw) in enumerate(self.SURFACE_STRIP_STEPS, start=1):
            tx = max(0.16, min(0.38, x + dx))
            ty = max(-0.17, min(0.17, y + dy))
            tz = max(0.035, min(above_z, strip_z + dz))
            if not self._pose_is_reachable(tx, ty, tz, pitch=pitch, yaw=yaw):
                self.logger.warning(
                    f"[DropCubeInBasket] skipping unreachable surface strip pose x={tx:.3f}, y={ty:.3f}, z={tz:.3f}, pitch={pitch:.2f}, yaw={yaw:.2f}"
                )
                continue
            if not self.manipulation.move_to_cartesian_pose(
                x=tx,
                y=ty,
                z=tz,
                roll=self.ROLL,
                pitch=pitch,
                yaw=yaw,
                duration=0.9,
                blocking=True,
                gripper_position=self.GRIPPER_OPEN_POSITION,
            ):
                continue
            moved = True
            self.manipulation.open_gripper(percent=self.GRIPPER_OPEN_PERCENT, duration=0.45, blocking=True)
            self._wait_for_fresh_image("wrist_image", previous_wrist, timeout_s=0.45)
            previous_wrist = self.wrist_image
            self._save_debug_snapshot(
                f"surface_strip_step_{index}",
                basket_detection=basket_detection,
                target_pose=target_pose,
            )
            held, _, detail = self._holding_state()
            if not held:
                self._feedback(f"Surface strip cleared held-cube evidence: {detail}")
                break
        return moved

    def _verify_drop(self) -> tuple[bool, bool, str]:
        previous_main = self.main_image
        previous_wrist = self.wrist_image
        time.sleep(0.5)
        self._wait_for_fresh_image("main_image", previous_main, timeout_s=0.8)
        self._wait_for_fresh_image("wrist_image", previous_wrist, timeout_s=0.8)
        wrist_cube = detect_cube(self.wrist_image)
        basket = detect_basket(self.main_image)
        cube_in_basket = self._main_cube_inside_basket(basket)
        held, clear_empty, gripper_detail = self._holding_state()

        basket_visible = basket is not None and basket.confidence >= 0.34
        wrist_cube_in_gripper = (
            wrist_cube is not None
            and wrist_cube.confidence >= 0.35
            and self._wrist_cube_in_gripper(wrist_cube)
        )
        wrist_clear = wrist_cube is None or wrist_cube.confidence < 0.25 or not wrist_cube_in_gripper
        if held:
            return False, True, f"cube still appears held; wrist_cube={wrist_cube.as_dict() if wrist_cube else None}; basket={basket.as_dict() if basket else None}; {gripper_detail}"
        if basket_visible and cube_in_basket is not None and (wrist_clear or clear_empty):
            basket_detail = basket.as_dict() if basket else None
            return True, False, f"gripper_empty_or_clear=True; basket={basket_detail}; cube_in_basket={cube_in_basket.as_dict()}; wrist_cube={wrist_cube.as_dict() if wrist_cube else None}; {gripper_detail}"
        return False, False, f"no cube verified inside basket opening; wrist_cube={wrist_cube.as_dict() if wrist_cube else None}; basket={basket.as_dict() if basket else None}; {gripper_detail}"

    def _main_cube_inside_basket(self, basket: VisionDetection | None) -> VisionDetection | None:
        if basket is None or basket.confidence < 0.34:
            return None
        candidates = detect_cubes(self.main_image, max_candidates=16)
        if not candidates:
            return None

        basket_left = basket.x_center - basket.width / 2.0 - 0.020
        basket_right = basket.x_center + basket.width / 2.0 + 0.020
        basket_top = basket.y_center - basket.height / 2.0 - 0.020
        opening_bottom = basket.y_center + basket.height * 0.08

        best: VisionDetection | None = None
        best_score = -1.0
        for candidate in candidates:
            if candidate.confidence < 0.30:
                continue
            if not (
                basket_left <= candidate.x_center <= basket_right
                and basket_top <= candidate.y_center <= opening_bottom
            ):
                continue
            score = candidate.confidence + candidate.area * 10.0
            if score > best_score:
                best = candidate
                best_score = score
        return best

    def _wrist_cube_in_gripper(self, detection: VisionDetection) -> bool:
        left = detection.x_center - detection.width / 2.0
        right = detection.x_center + detection.width / 2.0
        top = detection.y_center - detection.height / 2.0
        bottom = detection.y_center + detection.height / 2.0
        return (
            0.35 <= detection.x_center <= 0.65
            and 0.45 <= detection.y_center <= 0.92
            and left > 0.03
            and right < 0.97
            and top > 0.14
            and bottom < 0.99
        )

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

        open_like = position is not None and position > 0.35
        closed_like = position is not None and position < 0.08
        held_by_effort = effort is not None and effort >= self.GRASP_EFFORT_HELD_THRESHOLD and not open_like
        wrist_held, wrist_detail = self._wrist_holding_evidence()
        held_by_position = bool(closed_like and (held_by_effort or wrist_held))
        clear_empty = bool(open_like or (closed_like and not held_by_effort and not wrist_held))
        detail = f"gripper_position={position}, gripper_effort={effort}; {wrist_detail}"
        held = held_by_position or held_by_effort or wrist_held
        return held, clear_empty and not held_by_effort and not wrist_held, detail

    def _wrist_holding_evidence(self) -> tuple[bool, str]:
        cv2 = getattr(_cube_vision, "cv2", None)
        np = getattr(_cube_vision, "np", None)
        if cv2 is None or np is None:
            return False, "wrist_holding_unavailable"
        image = _cube_vision.decode_b64_image(self.wrist_image)
        if image is None:
            return False, "wrist_holding_no_image"

        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 45, 55]), np.array([179, 255, 255]))
        mask[: int(h * 0.18), :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: tuple[float, dict[str, float]] | None = None
        for contour in contours:
            area_px = cv2.contourArea(contour)
            if area_px < w * h * 0.018:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw <= 0 or bh <= 0:
                continue
            x_center = (x + bw / 2.0) / float(w)
            y_center = (y + bh / 2.0) / float(h)
            width = bw / float(w)
            height = bh / float(h)
            bottom = (y + bh) / float(h)
            # After release the wrist camera often sees floor cubes between the
            # open jaws. Treat only large, centered, lower-frame blobs as
            # plausible evidence that a cube is still trapped in the gripper.
            if width < 0.16 or height < 0.18 or bottom < 0.78 or y_center < 0.62:
                continue
            if width > 0.56 or height > 0.58:
                continue
            if x_center < 0.38 or x_center > 0.66:
                continue
            patch = mask[y : y + bh, x : x + bw]
            fill = float(cv2.countNonZero(patch)) / float(max(1, bw * bh))
            if fill < 0.12:
                continue
            score = width * height * fill
            detail = {
                "x_center": round(float(x_center), 3),
                "y_center": round(float(y_center), 3),
                "width": round(float(width), 3),
                "height": round(float(height), 3),
                "bottom": round(float(bottom), 3),
                "fill": round(float(fill), 3),
            }
            if best is None or score > best[0]:
                best = (score, detail)

        if best is None:
            return False, "wrist_holding=False"
        return True, f"wrist_holding=True blob={best[1]}"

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
