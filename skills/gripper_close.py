"""gripper_close v1.0.0 — close the gripper; validate via effort[5] contact check."""
import time
from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class GripperClose(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    # abs(effort[5]) must exceed this to count as contact with an object
    MIN_CONTACT_EFFORT = 8.0

    @property
    def name(self) -> str:
        return "gripper_close"

    def guidelines(self) -> str:
        return (
            "Close the gripper. "
            "`strength` (0.0–0.45, default 0.24). `duration` seconds (default 0.8). "
            "`max_retries` (default 2). "
            "FAILURE if the gripper closes but effort[5] stays below the contact "
            "threshold — this means the gripper is likely empty. "
            "Use `close_strength` > 0.24 if cubes are slipping, but stay ≤ 0.45."
        )

    def execute(self, strength: float = 0.24, duration: float = 0.8, max_retries: int = 2):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        strength = max(0.05, min(0.45, float(strength)))
        duration = float(duration)

        def _close() -> NodeResult:
            self.manipulation.spin_node_to_refresh_topics(count=40, timeout_sec=0.02)
            if not self.manipulation.close_gripper(strength=strength, duration=duration, blocking=True):
                return NodeResult.fail("close_gripper returned False")
            time.sleep(0.3)
            return self._validate_closed()

        result = Retry(Action(_close, "gripper_close"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("closed" if result.succeeded else "close failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def _validate_closed(self) -> NodeResult:
        self.manipulation.spin_node_to_refresh_topics(count=10, timeout_sec=0.02)
        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None:
            return NodeResult.ok("closed (effort unverified — no arm_state)")
        effort_vals = getattr(arm_state, "effort", None)
        if not effort_vals or len(effort_vals) < 6:
            return NodeResult.ok("closed (effort unverified — no data)")
        effort = abs(float(effort_vals[5]))
        if effort >= self.MIN_CONTACT_EFFORT:
            return NodeResult.ok(f"closed effort={effort:.1f} (contact confirmed)")
        return NodeResult.fail(
            f"closed but effort={effort:.1f} < {self.MIN_CONTACT_EFFORT} (likely empty)"
        )

    def cancel(self) -> str:
        return "gripper_close cancelled"
