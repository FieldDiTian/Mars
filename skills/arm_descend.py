"""arm_descend v1.0.0 — lower EE straight down by dz; validate Z decreased."""
import time
from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class ArmDescend(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    Z_TOLERANCE_M = 0.015

    @property
    def name(self) -> str:
        return "arm_descend"

    def guidelines(self) -> str:
        return (
            "Lower the end-effector straight down by `dz` meters, keeping XY and orientation. "
            "`dz` must be positive (default 0.03). `duration` seconds (default 0.8). "
            "`max_retries` (default 1). "
            "FAILURE if current EE pose is unknown or if the arm does not move. "
            "Use small dz (≤ 0.04 m) to avoid slamming into the surface."
        )

    def execute(self, dz: float = 0.03, duration: float = 0.8, max_retries: int = 1):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        dz = abs(float(dz))
        duration = float(duration)

        pose = self.manipulation.get_current_end_effector_pose()
        if pose is None:
            return "cannot descend — current EE pose unknown", SkillResult.FAILURE
        pos0 = pose.get("position", {})
        start_z = float(pos0.get("z", 0.0))
        start_x = float(pos0.get("x", 0.15))
        start_y = float(pos0.get("y", 0.0))
        target_z = start_z - dz

        def _descend() -> NodeResult:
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
                return NodeResult.ok(f"descended ~{dz:.3f} m (unverified)")
            actual_z = float(actual.get("position", {}).get("z", start_z))
            z_drop = start_z - actual_z
            if z_drop >= dz - self.Z_TOLERANCE_M:
                return NodeResult.ok(f"descended {z_drop:.3f} m (target {dz:.3f} m)")
            return NodeResult.fail(f"descended only {z_drop:.3f} m, expected ≥ {dz - self.Z_TOLERANCE_M:.3f} m")

        result = Retry(Action(_descend, "arm_descend"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("descended" if result.succeeded else "descend failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def cancel(self) -> str:
        return "arm_descend cancelled"
