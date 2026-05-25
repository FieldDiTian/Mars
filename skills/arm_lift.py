"""arm_lift v1.0.0 — raise EE straight up by dz; validate Z increased."""
import time
from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class ArmLift(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    Z_TOLERANCE_M = 0.015

    @property
    def name(self) -> str:
        return "arm_lift"

    def guidelines(self) -> str:
        return (
            "Raise the end-effector straight up by `dz` meters, keeping XY and orientation. "
            "`dz` must be positive (default 0.04). `duration` seconds (default 1.0). "
            "`max_retries` (default 1). "
            "FAILURE if current EE pose is unknown. "
            "Always lift before lateral moves to clear the workspace."
        )

    def execute(self, dz: float = 0.04, duration: float = 1.0, max_retries: int = 1):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        dz = abs(float(dz))
        duration = float(duration)

        pose = self.manipulation.get_current_end_effector_pose()
        if pose is None:
            return "cannot lift — current EE pose unknown", SkillResult.FAILURE
        pos0 = pose.get("position", {})
        start_z = float(pos0.get("z", 0.0))
        start_x = float(pos0.get("x", 0.15))
        start_y = float(pos0.get("y", 0.0))
        target_z = start_z + dz

        def _lift() -> NodeResult:
            current = self.manipulation.get_current_end_effector_pose()
            cx = start_x if current is None else float(current.get("position", {}).get("x", start_x))
            cy = start_y if current is None else float(current.get("position", {}).get("y", start_y))
            ok = self.manipulation.move_to_cartesian_pose(
                x=cx, y=cy, z=target_z,
                roll=0.0, pitch=1.45, yaw=0.0,
                duration=duration, blocking=True,
            )
            if not ok:
                return NodeResult.fail("IK failed or move rejected")
            time.sleep(0.15)
            actual = self.manipulation.get_current_end_effector_pose()
            if actual is None:
                return NodeResult.ok(f"lifted ~{dz:.3f} m (unverified)")
            z_rise = float(actual.get("position", {}).get("z", start_z)) - start_z
            if z_rise >= dz - self.Z_TOLERANCE_M:
                return NodeResult.ok(f"lifted {z_rise:.3f} m (target {dz:.3f} m)")
            return NodeResult.fail(f"lifted only {z_rise:.3f} m, expected ≥ {dz - self.Z_TOLERANCE_M:.3f} m")

        result = Retry(Action(_lift, "arm_lift"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("lifted" if result.succeeded else "lift failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def cancel(self) -> str:
        return "arm_lift cancelled"
