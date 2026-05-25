"""head_tilt v1.0.0 — set head pitch; validate via head position read-back."""
import time
from brain_client.skill_types import Interface, InterfaceType, RobotState, RobotStateType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class HeadTilt(Skill):
    head = Interface(InterfaceType.HEAD)
    head_position = RobotState(RobotStateType.LAST_HEAD_POSITION)

    POSITION_TOLERANCE_DEG = 5.0
    SETTLE_S = 0.8

    @property
    def name(self) -> str:
        return "head_tilt"

    def guidelines(self) -> str:
        return (
            "Set the head pitch to `degrees` (negative = look down, positive = look up). "
            "Default -25° (floor-scan angle). `max_retries` (default 1). "
            "Validates via head position read-back within "
            f"±{self.POSITION_TOLERANCE_DEG}°."
        )

    def execute(self, degrees: float = -25.0, max_retries: int = 1):
        if self.head is None:
            return "no head interface", SkillResult.FAILURE
        degrees = float(degrees)

        def _tilt() -> NodeResult:
            self.head.set_position(degrees)
            time.sleep(self.SETTLE_S)
            return self._validate_position(degrees)

        result = Retry(Action(_tilt, "head_tilt"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("tilted" if result.succeeded else "tilt failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def _validate_position(self, target_deg: float) -> NodeResult:
        pos = self.head_position
        if pos is None:
            return NodeResult.ok(f"tilt sent to {target_deg}° (position unverified)")
        try:
            actual = float(pos) if not hasattr(pos, "__iter__") else float(list(pos)[0])
        except Exception:
            return NodeResult.ok(f"tilt sent to {target_deg}° (position parse failed)")
        err = abs(actual - target_deg)
        if err <= self.POSITION_TOLERANCE_DEG:
            return NodeResult.ok(f"head at {actual:.1f}° (target {target_deg}°)")
        return NodeResult.fail(f"head at {actual:.1f}° but target={target_deg}°, err={err:.1f}°")

    def cancel(self) -> str:
        return "head_tilt cancelled"
