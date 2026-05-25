"""arm_home v1.0.0 — move all joints to the safe home pose; validate via joint read-back."""
import json
import os
import time
from pathlib import Path

from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry

_HOME_PATH = Path(os.environ.get("INNATE_OS_ROOT", str(Path.home() / "innate-os"))) / "config" / "arm" / "home.json"

# Safe home that avoids self-collision (all-zeros hits the chassis on this robot)
_FALLBACK_HOME = [0.0, -0.5, 0.5, 0.3, 0.0, 0.85]


def _load_home() -> list[float]:
    try:
        if _HOME_PATH.is_file():
            j = json.loads(_HOME_PATH.read_text()).get("joints")
            if isinstance(j, list) and len(j) == 6:
                return [float(v) for v in j]
    except Exception:
        pass
    return list(_FALLBACK_HOME)


class ArmHome(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    JOINT_TOLERANCE_RAD = 0.15

    @property
    def name(self) -> str:
        return "arm_home"

    def guidelines(self) -> str:
        return (
            "Move all arm joints to the safe home pose from "
            f"{_HOME_PATH} (fallback {_FALLBACK_HOME}). "
            "`duration` seconds (default 2.5). `max_retries` (default 2). "
            "Validates that joints reach within "
            f"{self.JOINT_TOLERANCE_RAD} rad of home after motion completes."
        )

    def execute(self, duration: float = 2.5, max_retries: int = 2):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        home = _load_home()
        duration = float(duration)

        def _move() -> NodeResult:
            self.manipulation.spin_node_to_refresh_topics(count=10, timeout_sec=0.02)
            if not self.manipulation.move_to_joint_positions(
                joint_positions=home, duration=int(duration), blocking=False
            ):
                return NodeResult.fail("move_to_joint_positions returned False")
            time.sleep(duration + 0.3)
            return self._validate_at_home(home)

        result = Retry(Action(_move, "arm_home"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("at home" if result.succeeded else "home move failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def _validate_at_home(self, home: list[float]) -> NodeResult:
        self.manipulation.spin_node_to_refresh_topics(count=15, timeout_sec=0.02)
        arm_state = getattr(self.manipulation, "_arm_state", None)
        if arm_state is None or not getattr(arm_state, "position", None) or len(arm_state.position) < 6:
            return NodeResult.ok("home sent (position unverified — no arm_state)")
        errors = [abs(float(arm_state.position[i]) - home[i]) for i in range(6)]
        max_err = max(errors)
        if max_err <= self.JOINT_TOLERANCE_RAD:
            return NodeResult.ok(f"at home max_joint_err={max_err:.3f} rad")
        worst = errors.index(max_err)
        return NodeResult.fail(
            f"home not reached: joint[{worst}] err={max_err:.3f} rad > {self.JOINT_TOLERANCE_RAD}"
        )

    def cancel(self) -> str:
        return "arm_home cancelled"
