"""gripper_open v1.0.0 — open the parallel gripper; validate via joint position."""
import time
from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class GripperOpen(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    # joint[5] must reach this position for open to be considered successful
    OPEN_POSITION_MIN = 0.60

    @property
    def name(self) -> str:
        return "gripper_open"

    def guidelines(self) -> str:
        return (
            "Open the parallel gripper. "
            "`percent` (0–100, default 100). `duration` seconds (default 0.5). "
            "`max_retries` (default 2). "
            "Validates via joint[5] position read-back; FAILURE if the finger "
            "does not reach the open threshold after all retries."
        )

    def execute(self, percent: float = 100.0, duration: float = 0.5, max_retries: int = 2):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        percent = float(percent)
        duration = float(duration)

        def _open() -> NodeResult:
            self.manipulation.spin_node_to_refresh_topics(count=40, timeout_sec=0.02)
            if not self.manipulation.open_gripper(percent=percent, duration=duration, blocking=False):
                return NodeResult.fail("open_gripper returned False")
            time.sleep(duration + 0.1)
            return self._validate_open()

        result = Retry(Action(_open, "gripper_open"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("opened" if result.succeeded else "open failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def _validate_open(self) -> NodeResult:
        self.manipulation.spin_node_to_refresh_topics(count=10, timeout_sec=0.02)
        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None or not getattr(arm_state, "position", None) or len(arm_state.position) < 6:
            return NodeResult.ok("open sent (position unverified — no arm_state)")
        pos = float(arm_state.position[5])
        if pos >= self.OPEN_POSITION_MIN:
            return NodeResult.ok(f"open verified pos={pos:.3f}")
        return NodeResult.fail(f"open sent but pos={pos:.3f} < {self.OPEN_POSITION_MIN} (may be stuck)")

    def cancel(self) -> str:
        return "gripper_open cancelled"
