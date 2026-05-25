#!/usr/bin/env python3
"""
Operator script: autonomous cube pick-and-place loop.

Usage (with ROS stack running):
    python3 ~/innate-os/scripts/run_pick_and_place.py [--max-cubes N] [--dry-run]

The script calls pick_up_cube and drop_cube_in_basket via the ROS
skills action server in a loop until no cubes remain, a stop is requested,
or a hardware failure occurs.

Safety:
- Arm goes home after every pick/drop cycle.
- Base motions are limited to the skills' built-in scan rotations.
- Script is interruptible with Ctrl-C at any await/sleep point.
- All results and BT traces are printed to stdout and logged to
  ~/innate-os/runs/pick_and_place/run_<timestamp>.log

Requirements (on the Jetson before running):
    ros2 launch brain_client brain_client.launch.py   # must already be running
    # or use: tmux attach -t discovery and verify brain window is live
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

# ── ROS 2 bootstrap ───────────────────────────────────────────────────────────
try:
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from brain_messages.action import ExecuteSkill
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False


LOG_DIR = Path(os.environ.get("INNATE_OS_ROOT", Path.home() / "innate-os")) / "runs" / "pick_and_place"

SKILL_PREFIX = "innate-os"  # namespace used by the skill loader


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class PickAndPlaceRunner:
    """Drives the pick-and-place loop via the ROS skills action server."""

    def __init__(self, node: "Node", log_path: Path, dry_run: bool = False):
        self._node = node
        self._log_path = log_path
        self._dry_run = dry_run
        self._stop = False
        self._client: ActionClient | None = None
        self._logger = self._build_logger(log_path)
        signal.signal(signal.SIGINT, self._on_sigint)

    def _build_logger(self, log_path: Path) -> logging.Logger:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("pick_and_place")
        logger.setLevel(logging.DEBUG)
        fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s")
        fh = logging.FileHandler(str(log_path))
        fh.setFormatter(fmt)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
        return logger

    def _on_sigint(self, *_):
        self._logger.warning("Ctrl-C received — stopping after current skill")
        self._stop = True

    def _action_client(self) -> ActionClient:
        if self._client is None:
            self._client = ActionClient(self._node, ExecuteSkill, "execute_skill")
        return self._client

    def _call_skill(self, skill_name: str, params: dict, timeout_s: float = 120.0) -> tuple[bool, str]:
        """
        Call a skill via the action server.
        Returns (success: bool, message: str).
        """
        skill_type = f"{SKILL_PREFIX}/{skill_name}"
        inputs_json = json.dumps(params)
        self._logger.info(f"→ {skill_type}  params={inputs_json}")

        if self._dry_run:
            self._logger.info("  [DRY-RUN] skipping hardware call")
            return True, f"DRY_RUN: {skill_type}"

        client = self._action_client()
        if not client.wait_for_server(timeout_sec=10.0):
            return False, "execute_skill action server not available"

        goal = ExecuteSkill.Goal()
        goal.skill_type = skill_type
        goal.inputs = inputs_json

        feedback_lines: list[str] = []

        def _on_feedback(fb_msg):
            fb = fb_msg.feedback.feedback
            if fb:
                feedback_lines.append(fb)
                self._logger.debug(f"  FB: {fb}")

        future = client.send_goal_async(goal, feedback_callback=_on_feedback)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=15.0)
        if not future.done():
            return False, "goal acceptance timed out"
        goal_handle = future.result()
        if not goal_handle.accepted:
            return False, "goal rejected by action server"

        result_future = goal_handle.get_result_async()
        deadline = time.time() + timeout_s
        while not result_future.done():
            rclpy.spin_once(self._node, timeout_sec=0.1)
            if time.time() > deadline:
                goal_handle.cancel_goal_async()
                return False, f"skill timed out after {timeout_s}s"
            if self._stop:
                goal_handle.cancel_goal_async()
                return False, "interrupted by operator"

        result = result_future.result().result
        return result.success, result.message

    # ── high-level pick/place helpers ─────────────────────────────────────────

    def _pick(self, attempt: int = 0) -> tuple[str, bool]:
        """
        Run pick_up_cube with escalating scan steps.
        Returns (result_msg, cube_held).
        """
        scan_steps = [12, 18, 24][min(attempt, 2)]
        params: dict = {
            "max_scan_steps": scan_steps,
            "strict_verification": False,
        }
        if attempt == 1:
            params["grasp_z_offset_m"] = -0.005
            params["close_strength"] = 0.30
        elif attempt == 2:
            params["forward_offset_m"] = -0.03

        ok, msg = self._call_skill("pick_up_cube", params)
        cube_held = ok and ("GRASP_SUCCESS" in msg or "GRASP_SUCCESS_UNCERTAIN" in msg)
        return msg, cube_held

    def _drop(self, attempt: int = 0) -> tuple[str, bool]:
        """
        Run drop_cube_in_basket.
        Returns (result_msg, dropped_ok).
        """
        params: dict = {"strict_verification": True, "max_scan_steps": 10}
        if attempt == 1:
            params["max_scan_steps"] = 16
        elif attempt == 2:
            params["forward_offset_m"] = -0.03

        ok, msg = self._call_skill("drop_cube_in_basket", params)
        dropped = ok and ("DROP_SUCCESS" in msg)
        return msg, dropped

    def _home_arm(self):
        self._call_skill("arm_home", {"duration": 2.5}, timeout_s=15.0)

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self, max_cubes: int = 99) -> int:
        """
        Pick-and-place loop.
        Returns the number of cubes successfully placed.
        """
        placed = 0
        consecutive_not_found = 0
        MAX_NOT_FOUND = 3  # 3 escalating scans before stopping

        self._logger.info("=" * 60)
        self._logger.info("Pick-and-place loop starting")
        self._logger.info(f"  max_cubes={max_cubes}  dry_run={self._dry_run}")
        self._logger.info("=" * 60)

        while not self._stop and placed < max_cubes:
            self._logger.info(f"\n── Cycle {placed + 1} ──")

            # ── PICK ──────────────────────────────────────────────────────────
            cube_held = False
            for pick_attempt in range(3):
                if self._stop:
                    break
                pick_msg, cube_held = self._pick(attempt=pick_attempt)
                self._logger.info(f"pick attempt {pick_attempt + 1}: {pick_msg}")

                if cube_held:
                    consecutive_not_found = 0
                    break

                if "CUBE_NOT_FOUND" in pick_msg:
                    consecutive_not_found += 1
                    if consecutive_not_found >= MAX_NOT_FOUND:
                        self._logger.info("No more cubes visible after 3 escalating scans — done.")
                        self._home_arm()
                        return placed
                    self._logger.info(f"Cube not found ({consecutive_not_found}/{MAX_NOT_FOUND}); escalating scan")
                    continue

                if any(code in pick_msg for code in ("ARM_INIT_FAILED", "GRIPPER_FAILED")):
                    self._logger.warning(f"Hardware failure: {pick_msg}")
                    self._call_skill("arm_utils", {"command": "reboot_arm"}, timeout_s=30.0)
                    time.sleep(2.0)
                    continue

                # Other failure (IK_FAILED, etc.) — try next attempt with offsets
                self._logger.info(f"Pick failed ({pick_msg}); trying with adjusted offsets")

            if not cube_held:
                self._logger.warning("Pick failed after 3 attempts — stopping loop")
                break

            # ── DROP ──────────────────────────────────────────────────────────
            dropped = False
            for drop_attempt in range(3):
                if self._stop:
                    break
                drop_msg, dropped = self._drop(attempt=drop_attempt)
                self._logger.info(f"drop attempt {drop_attempt + 1}: {drop_msg}")

                if dropped:
                    placed += 1
                    self._logger.info(f"✓ Cube {placed} placed successfully")
                    break

                if "NO_CUBE_HELD" in drop_msg:
                    self._logger.warning("Gripper empty before drop — returning to pick")
                    break

                if "BASKET_NOT_FOUND" in drop_msg:
                    self._logger.warning("Basket not found; escalating scan")
                    continue

                if "ARM_INIT_FAILED" in drop_msg:
                    self._call_skill("arm_utils", {"command": "reboot_arm"}, timeout_s=30.0)
                    time.sleep(2.0)
                    continue

            if not dropped:
                self._logger.warning("Drop failed after 3 attempts — continuing to next pick")

            self._home_arm()

        self._logger.info("=" * 60)
        self._logger.info(f"Loop ended. Cubes placed: {placed}")
        self._logger.info("=" * 60)
        return placed


def main():
    parser = argparse.ArgumentParser(description="Cube pick-and-place operator script")
    parser.add_argument("--max-cubes", type=int, default=20, help="Maximum cubes to place (default: 20)")
    parser.add_argument("--dry-run", action="store_true", help="Log planned skill calls without calling hardware")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"run_{stamp}.log"

    if not ROS_AVAILABLE:
        print("ERROR: rclpy or brain_messages not available.")
        print("Make sure the ROS environment is sourced:")
        print("  source ~/innate-os/ros2_ws/install/setup.bash")
        sys.exit(1)

    rclpy.init()
    node = rclpy.create_node("pick_and_place_runner")

    try:
        runner = PickAndPlaceRunner(node=node, log_path=log_path, dry_run=args.dry_run)
        placed = runner.run(max_cubes=args.max_cubes)
        print(f"\nDone — {placed} cubes placed. Log: {log_path}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
