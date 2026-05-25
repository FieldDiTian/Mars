"""detect_basket v1.0.0 — find the wooden basket in the main camera; return JSON."""
import json
import time
from brain_client.skill_types import RobotState, RobotStateType, Skill, SkillResult
from skills._bt import Action, NodeResult, Retry
from skills import _cube_vision


class DetectBasket(Skill):
    main_image = RobotState(RobotStateType.LAST_MAIN_CAMERA_IMAGE_B64)

    MIN_CONFIDENCE = 0.20
    WAIT_S = 2.0

    @property
    def name(self) -> str:
        return "detect_basket"

    def guidelines(self) -> str:
        return (
            "Detect the wooden basket in the main camera image. "
            "`min_confidence` (default 0.20). `wait_s` poll timeout (default 2.0). "
            "`max_retries` (default 2). "
            "Returns JSON on SUCCESS: {label, confidence, x_center, y_center, width, height, source}. "
            "FAILURE if no basket found above threshold. "
            "The skill does not move — align the base before calling."
        )

    def execute(self, min_confidence: float = 0.20, wait_s: float = 2.0, max_retries: int = 2):
        min_confidence = float(min_confidence)
        deadline = time.time() + float(wait_s)

        def _detect() -> NodeResult:
            img = None
            while time.time() < deadline:
                img = self.main_image
                if img:
                    break
                time.sleep(0.1)
            if not img:
                return NodeResult.fail("no camera frame available")
            detection = _cube_vision.detect_wooden_basket(img)
            if detection is None:
                detection = _cube_vision.detect_basket(img)
            if detection is None:
                return NodeResult.fail("no basket detected in image")
            if detection.confidence < min_confidence:
                return NodeResult.fail(
                    f"basket confidence={detection.confidence:.2f} < {min_confidence}"
                )
            return NodeResult.ok(json.dumps(detection.as_dict()))

        result = Retry(Action(_detect, "detect_basket"), max_attempts=max_retries + 1, delay_s=0.3).tick()
        msg = result.detail or ("no basket" if not result.succeeded else "basket found")
        return msg, SkillResult.SUCCESS if result.succeeded else SkillResult.FAILURE

    def cancel(self) -> str:
        return "detect_basket cancelled"
