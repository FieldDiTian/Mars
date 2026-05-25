"""arm_get_pose v1.0.0 — read current EE pose; return as JSON string. No motion."""
import json
from brain_client.skill_types import Interface, InterfaceType, Skill, SkillResult


class ArmGetPose(Skill):
    manipulation = Interface(InterfaceType.MANIPULATION)

    @property
    def name(self) -> str:
        return "arm_get_pose"

    def guidelines(self) -> str:
        return (
            "Read the current end-effector pose (x, y, z, roll, pitch, yaw) in base_link "
            "and return it as a JSON string. No motion. "
            "FAILURE only if the manipulation interface is missing or FK returns nothing."
        )

    def execute(self):
        if self.manipulation is None:
            return "no manipulation interface", SkillResult.FAILURE
        self.manipulation.spin_node_to_refresh_topics(count=15, timeout_sec=0.02)
        pose = self.manipulation.get_current_end_effector_pose()
        if pose is None:
            return "EE pose unavailable — no arm_state or FK not ready", SkillResult.FAILURE
        pos = pose.get("position", {})
        flat = {
            "x": round(float(pos.get("x", 0)), 4),
            "y": round(float(pos.get("y", 0)), 4),
            "z": round(float(pos.get("z", 0)), 4),
            "frame_id": pose.get("frame_id", ""),
        }
        return json.dumps(flat), SkillResult.SUCCESS

    def cancel(self) -> str:
        return "arm_get_pose cancelled"
