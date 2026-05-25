"""base_rotate v1.0.0 — rotate the base by radians; validate via odometry."""
import math
import time
from brain_client.skill_types import Interface, InterfaceType, RobotState, RobotStateType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class BaseRotate(Skill):
    mobility = Interface(InterfaceType.MOBILITY)
    odom = RobotState(RobotStateType.LAST_ODOM)

    ANGLE_TOLERANCE_RAD = 0.10
    MAX_STEP_RAD = 0.35

    @property
    def name(self) -> str:
        return "base_rotate"

    def guidelines(self) -> str:
        return (
            "Rotate the robot base by `radians` (positive = counter-clockwise). "
            "Clamped to ±0.35 rad per call. `max_retries` (default 1). "
            "Validates via odometry yaw change. "
            "For large rotations, call repeatedly or use navigate_to_position."
        )

    def execute(self, radians: float = 0.0, max_retries: int = 1):
        if self.mobility is None:
            return "no mobility interface", SkillResult.FAILURE
        radians = max(-self.MAX_STEP_RAD, min(self.MAX_STEP_RAD, float(radians)))
        if abs(radians) < 0.01:
            return "no rotation needed", SkillResult.SUCCESS

        start_yaw = self._current_yaw()

        def _rotate() -> NodeResult:
            ok = self.mobility.rotate(radians)
            if not ok:
                return NodeResult.fail("mobility.rotate returned False")
            time.sleep(abs(radians) / 0.8 + 0.3)
            return self._validate_rotation(start_yaw, radians)

        result = Retry(Action(_rotate, "base_rotate"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("rotated" if result.succeeded else "rotate failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def _current_yaw(self) -> float | None:
        odom = self.odom
        if odom is None:
            return None
        try:
            q = odom.pose.pose.orientation
            siny = 2.0 * (q.w * q.z + q.x * q.y)
            cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            return math.atan2(siny, cosy)
        except Exception:
            return None

    def _validate_rotation(self, start_yaw: float | None, commanded: float) -> NodeResult:
        if start_yaw is None:
            return NodeResult.ok(f"rotate sent {commanded:.3f} rad (odometry unavailable)")
        end_yaw = self._current_yaw()
        if end_yaw is None:
            return NodeResult.ok(f"rotate sent {commanded:.3f} rad (odometry unverified)")
        delta = end_yaw - start_yaw
        # Wrap to [-pi, pi]
        delta = (delta + math.pi) % (2 * math.pi) - math.pi
        err = abs(delta - commanded)
        if err <= self.ANGLE_TOLERANCE_RAD:
            return NodeResult.ok(f"rotated {delta:.3f} rad (target {commanded:.3f} rad)")
        return NodeResult.fail(f"rotation err={err:.3f} rad (got {delta:.3f}, commanded {commanded:.3f})")

    def cancel(self) -> str:
        return "base_rotate cancelled"
