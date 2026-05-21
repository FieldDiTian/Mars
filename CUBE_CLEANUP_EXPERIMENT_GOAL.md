# Cube Cleanup Experiment Goal

Current goal: use the robot to pick every cube on the white-ground work area and place the cubes into the basket.

Constraints:
- Only pick cubes that are on the white ground.
- Do not drive outside the white-ground boundary.
- Keep wheel motions small and conservative to avoid power cuts.
- If a grasp fails, reposition with the wheels and try again instead of getting stuck searching.
- Use all available hardware: main camera, wrist camera, arm, gripper, head, and wheels.
- If cubes are clustered, use small wheel/arm/gripper actions to make them easier to isolate.
- Use saved debug images and metadata from pickup/drop attempts to guide retries.
- The final desired behavior is an agent loop that keeps picking cubes and dropping them into the basket until no white-ground cubes remain.
