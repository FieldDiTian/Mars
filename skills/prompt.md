# skills/ — primitive skill catalogue and composition guide

## Architecture

Skills are loaded from this directory by the brain_client skill loader.
Files starting with `_` are helpers (not loaded as skills):
- `_bt.py` — lightweight behaviour-tree primitives
- `_cube_vision.py` — shared OpenCV detection utilities

## Behaviour tree infrastructure (`_bt.py`)

Every robot task is structured as a **behaviour tree**:

| Node | Semantics |
|------|-----------|
| `Sequence(children)` | All must succeed (AND). Short-circuits on first FAILURE. |
| `Fallback(children)` | First to succeed wins (OR). Short-circuits on first SUCCESS. |
| `Retry(child, max_attempts)` | Re-ticks child up to N times on FAILURE. |
| `Action(fn)` | Leaf node. `fn()` returns `NodeResult`. |

`NodeResult.ok(detail)` / `NodeResult.fail(detail)` carry a trace string so every failure has a path.

## Primitive skills

Each primitive is **one verb, one method** — no compound motion, no retry on behalf of the caller unless built in.

### Design invariants

- **Built-in retry**: each primitive accepts `max_retries` (default 1–2) and wraps its action in `Retry(Action(...))`.
- **Sensor validation**: each primitive runs `_validate_*()` after acting. Validation uses sensors, never operator confirmation:
  - `gripper_close` → effort[5] ≥ MIN_CONTACT_EFFORT
  - `gripper_open` → joint[5] ≥ OPEN_POSITION_MIN
  - `arm_home` → joint error ≤ JOINT_TOLERANCE_RAD
  - `arm_move_to` → EE position error ≤ XYZ_TOLERANCE_M
  - `arm_descend` / `arm_lift` → Z change ≥ expected − Z_TOLERANCE_M
  - `detect_cube` / `detect_basket` → confidence ≥ min_confidence
  - `head_tilt` → head position within ±POSITION_TOLERANCE_DEG
  - `base_rotate` → odometry yaw change within ANGLE_TOLERANCE_RAD
- **FAILURE means something broke** — not "try again externally". The agent retries with different parameters, not by re-calling the same skill blindly.
- **No operator notification** — all feedback goes to ROS skill feedback channel and local debug snapshots under `/tmp/`.

### Catalogue

| Skill | Key parameter(s) | Validation |
|-------|-----------------|------------|
| `gripper_open` | `percent`, `duration` | joint[5] position |
| `gripper_close` | `strength`, `duration` | effort[5] contact |
| `arm_home` | `duration` | joint error < 0.15 rad |
| `arm_move_to` | `x,y,z,roll,pitch,yaw` | FK pose error < 0.025 m |
| `arm_descend` | `dz` | Z drop ≥ dz − 0.015 m |
| `arm_lift` | `dz` | Z rise ≥ dz − 0.015 m |
| `arm_get_pose` | — | FK available |
| `detect_cube` | `min_confidence` | confidence ≥ threshold |
| `detect_basket` | `min_confidence` | confidence ≥ threshold |
| `head_tilt` | `degrees` | position ± 5° |
| `base_rotate` | `radians` | odom yaw ± 0.10 rad |

## Composite skills

High-level skills compose primitives as a BT `Sequence` internally. Each step is a named BT `Action` node, so failure messages pinpoint exactly which step failed.

### `pick_up_cube` BT structure

```
Sequence("pick_up_cube") [
  check_interfaces
  Retry(arm_safe_initial, 2)       ← auto-reboots servos on joint_target_not_reached
  camera_clear
  head_and_boundary                ← tilt head; verify white ground visible
  find_and_align                   ← scan + base-align until cube is centred
  pregrasp                         ← IK-checked pre-grasp XY/Z
  Fallback(
    wrist_pregrasp_ok,             ← wrist cam confirms cube under gripper
    recover_and_repregrasp,        ← wheels + main cam recovery then redo
  )
  descend                          ← straight-line Z to grasp height
  Fallback(
    close_readiness_strict,        ← wrist close refine loop
    close_readiness_lenient,       ← lenient close-attempt check; aborts + raises if neither
  )
  close_gripper                    ← close at strength; fallback to joint position cmd
  lift                             ← raise to LIFT_Z
  Fallback(
    verify_primary,                ← effort+wrist verify; accepts UNCERTAIN unless strict
    verify_retry,                  ← re-descend and close once; accepts UNCERTAIN unless strict
  )
]
```

### `drop_cube_in_basket` BT structure

```
Sequence("drop_cube_in_basket") [
  check_interfaces
  check_holding                    ← fail early if gripper clearly empty
  arm_carry_pose                   ← joint-space carry; tilt head
  find_and_align_basket            ← scan + base-align until basket centred
  estimate_and_check_ik            ← depth-assisted drop pose; IK pre-check
  move_above_basket                ← cartesian to above_z
  Fallback(
    wrist_refine_move,             ← nudge laterally if wrist sees basket off-centre
    noop,                          ← skip if already centred
  )
  lower_to_release                 ← descend to release_z
  open_and_release                 ← open gripper; wiggle sequence if still held
  lift_after_release               ← raise to above_z
  Fallback(
    verify_drop_primary,           ← effort+wrist verify cube gone
    verify_drop_retry,             ← re-descend and release once; wiggle
  )
]
```

## Validation taxonomy

Three sensor signals are combined for grasp/drop verification:

1. **Effort** (`arm_state.effort[5]`): contact = abs(effort) ≥ threshold.
2. **Wrist camera**: cube visible between fingers (custom HSV + contour detector).
3. **Main camera visual diff**: cube absent from floor where it was detected.

A `verified` result requires convergent evidence from ≥ 2 signals. `clear_empty` means positive evidence of nothing. `uncertain` means signals conflict — accepted as success unless `strict_verification=True`.

## Safety invariants

- Joint home is `config/arm/home.json` (fallback `[0, -0.5, 0.5, 0.3, 0, 0.85]`). All-zeros self-collides.
- IK is reliable at x ∈ [0.14, 0.18] m from base_link. Outside that band it may drift silently.
- Max safe reach is ~0.27 m radius. Never command beyond that.
- Always `arm_home` / `arm_carry_pose` before base motion — prevents cable snag.
- `arm_descend` dz ≤ 0.04 m per step — prevents slamming the surface.

## Agent retry protocol

When a skill returns FAILURE, the agent should adjust parameters before retrying — not call identically:

| Failure code | Adjustment |
|--------------|-----------|
| `CUBE_NOT_FOUND` | increase `max_scan_steps` |
| `IK_FAILED` | try `forward_offset_m ± 0.03` or `lateral_offset_m ± 0.03` |
| `GRASP_EMPTY` | decrease `grasp_z_offset_m` by 0.005 and/or increase `close_strength` by 0.04 |
| `WRIST_NOT_GRASP_READY` | increase `max_scan_steps`; check head angle |
| `BASKET_NOT_FOUND` | increase `max_scan_steps`; check robot position |
| `DROP_VERIFY_FAILED` | retry with `lateral_offset_m ± 0.03` |

## Explainability

Every composite skill execution produces:
- **BT trace** in the return message: `"pick_up_cube failed: check_interfaces → arm_safe_initial → ... → verify_primary failed: clear empty"`
- **Debug snapshots** under `/tmp/pick_up_cube_debug/<timestamp>/` — numbered JPEG pairs (main + wrist) at each BT node transition
- **Structured failure codes** (all-caps prefix) for programmatic parsing

The BT trace is printed to the ROS skill feedback channel and captured in run logs.
