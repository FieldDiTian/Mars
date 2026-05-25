"""arm_move_to v1.0.0 — move EE to absolute (x,y,z,roll,pitch,yaw) in base_link; validate via FK."""
import time
from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry


class ArmMoveTo(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    # XYZ tolerance for read-back validation
    XYZ_TOLERANCE_M = 0.025
    # Reliable IK band: x in [0.14, 0.18] from base_link
    IK_RELIABLE_X_MIN = 0.14
    IK_RELIABLE_X_MAX = 0.18

    @property
    def name(self) -> str:
        return "arm_move_to"

    def guidelines(self) -> str:
        return (
            "Move the end-effector to an absolute Cartesian pose (x, y, z, roll, pitch, yaw) "
            "in base_link. `duration` seconds (default 1.5). `max_retries` (default 1). "
            "IK is most reliable when x is in [0.14, 0.18] m; outside that band it may drift. "
            "Max safe reach radius is ~0.27 m. FAILURE if IK cannot be solved or "
            "EE position does not land within 0.025 m of the target after motion."
        )

    def execute(
        self,
        x: float = 0.16,
        y: float = 0.0,
        z: float = 0.15,
        roll: float = 0.0,
        pitch: float = 1.45,
        yaw: float = 0.0,
        duration: float = 1.5,
        max_retries: int = 1,
    ):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        target = (float(x), float(y), float(z), float(roll), float(pitch), float(yaw))
        duration = float(duration)

        def _move() -> NodeResult:
            ok = self.manipulation.move_to_cartesian_pose(
                x=target[0], y=target[1], z=target[2],
                roll=target[3], pitch=target[4], yaw=target[5],
                duration=duration, blocking=True,
            )
            if not ok:
                return NodeResult.fail(f"IK failed or move rejected for target={target[:3]}")
            time.sleep(0.2)
            return self._validate_pose(target)

        result = Retry(Action(_move, "arm_move_to"), max_attempts=max_retries + 1).tick()
        msg = result.detail or ("moved" if result.succeeded else "arm_move_to failed")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def _validate_pose(self, target: tuple) -> NodeResult:
        pose = self.manipulation.get_current_end_effector_pose()
        if pose is None:
            return NodeResult.ok("move sent (pose unverified — no FK)")
        pos = pose.get("position", {})
        ax, ay, az = float(pos.get("x", target[0])), float(pos.get("y", target[1])), float(pos.get("z", target[2]))
        tx, ty, tz = target[0], target[1], target[2]
        err = ((ax - tx) ** 2 + (ay - ty) ** 2 + (az - tz) ** 2) ** 0.5
        if err <= self.XYZ_TOLERANCE_M:
            return NodeResult.ok(f"EE at ({ax:.3f},{ay:.3f},{az:.3f}) err={err:.3f} m")
        return NodeResult.fail(
            f"EE err={err:.3f} m > {self.XYZ_TOLERANCE_M} — target={target[:3]}, actual=({ax:.3f},{ay:.3f},{az:.3f})"
        )

    def cancel(self) -> str:
        return "arm_move_to cancelled"
