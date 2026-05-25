"""detect_cube v1.0.0 — find a cube in the main camera; return JSON with position."""
import json
import time
from brain_client.skill_types import RobotState, RobotStateType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry
from skills import _cube_vision


class DetectCube(Skill):
    main_image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    # Minimum confidence to accept a detection as valid
    MIN_CONFIDENCE = 0.25
    # Seconds to poll for the first camera frame
    WAIT_S = 2.0

    @property
    def name(self) -> str:
        return "detect_cube"

    def guidelines(self) -> str:
        return (
            "Detect a cube in the main camera image. "
            "`min_confidence` (default 0.25). `wait_s` poll timeout (default 2.0). "
            "`max_retries` (default 2). "
            "Returns JSON on SUCCESS: {label, confidence, x_center, y_center, width, height, source}. "
            "FAILURE if no cube found above the confidence threshold after all retries. "
            "The skill does not move the base or head — position the robot first."
        )

    def execute(self, min_confidence: float = 0.25, wait_s: float = 2.0, max_retries: int = 2):
        min_confidence = float(min_confidence)
        deadline = time.time() + float(wait_s)

        def _detect() -> NodeResult:
            # Poll until a fresh frame arrives
            img = None
            while time.time() < deadline:
                img = self.main_image
                if img:
                    break
                time.sleep(0.1)
            if not img:
                return NodeResult.fail("no camera frame available")
            candidates = _cube_vision.detect_cubes(img, max_candidates=8)
            if not candidates:
                return NodeResult.fail("no cube candidates found in image")
            best = candidates[0]
            if best.confidence < min_confidence:
                return NodeResult.fail(
                    f"best candidate confidence={best.confidence:.2f} < {min_confidence}"
                )
            return NodeResult.ok(json.dumps(best.as_dict()))

        result = Retry(Action(_detect, "detect_cube"), max_attempts=max_retries + 1, delay_s=0.3).tick()
        msg = result.detail or ("no cube" if not result.succeeded else "cube found")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def cancel(self) -> str:
        return "detect_cube cancelled"
