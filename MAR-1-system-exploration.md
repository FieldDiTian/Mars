# MAR-1 Remote System Exploration

Linear issue: MAR-1, "探索远端的系统"
Robot: Mars_black
Probe time: 2026-05-25 PDT / 2026-05-26 UTC
Probe mode: read-only over SSH from the local Codex/Symphony workspace

## Scope

This report records the currently observable remote system state for the black Mars robot.
The probes intentionally avoided live control paths:

- No ROS topic publishes.
- No ROS service calls.
- No ROS action goals.
- No motor, base, arm, head, gripper, or TTS commands.
- No code changes on the robot.

The only ROS operations used were graph and metadata reads such as node, topic, service,
and action listing plus selected topic metadata checks.

## Workspace Topology

The remote workspace root is `/home/jetson1`. The project-specific workspaces observed
there are:

| Path | Role | Observed state |
| --- | --- | --- |
| `/home/jetson1/.learning-harness` | Learning harness workspace | Git branch `white-5-25-26`, behind origin by 6 commits |
| `/home/jetson1/innate-os` | Innate OS runtime/system workspace | Git branch `jiayi-1-kevin`, dirty working tree |
| `/home/jetson1/symphony-workspaces` | Remote Symphony issue workspace root | Directory root, not itself a Git worktree |
| `/home/jetson1/skills` | Top-level robot skills workspace | Git branch `atomic-v1`, dirty working tree |

This matters because `innate-os` is only one workspace under `/home/jetson1`; it is not
the whole remote workspace.

## System Identity

SSH alias used: `marsbot-black-symphony`

Observed host identity:

| Field | Value |
| --- | --- |
| Hostname | `mars-the-40th` |
| User | `jetson1` |
| Home | `/home/jetson1` |
| Innate OS version | `0.5.1-18-g4492a85a-dirty` |
| Mode | `hardware` |
| Platform | `NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super` |
| ROS app | running under systemd |
| ROS tmux windows | 7 |
| DDS | Zenoh active |

Observed ROS tmux windows:

```text
0:app-bringup:2
1:arm-recorder:2
2:brain-nav:2
3:behaviors-inputs:2
4:cam-leader:2
5:ik-logger:2
6:training-uninavid:2
```

## Remote Git Status

`/home/jetson1/innate-os`:

```text
## jiayi-1-kevin...origin/jiayi-1-kevin
 M agents/cube_cleanup_agent.py
 M scripts/run_pick_and_place.py
 M skills/_bt.py
 M skills/drop_cube_in_basket.py
 M skills/gripper_close.py
 M skills/pick_up_cube.py
 M skills/prompt.md
?? scripts/run_line_placement.py
?? skills/place_cube_at_pose.py
?? skills/run_postmortem.py
```

`/home/jetson1/skills`:

```text
## atomic-v1...origin/atomic-v1
 M perception-cube-3d/skill.py
 M perception-cube-scan/skill.py
 M perception-read-joint6/skill.py
 M perception-select-target/skill.py
 M task-pick-and-drop/skill.py
?? evaluation-hf-upload/
?? task-scan-rotate-grasp/
```

`/home/jetson1/symphony-workspaces/MAR-1` exists and contains a cloned repository
layout, including `.git`, `.venv`, `agents`, `config`, `dds`, `docs`, `inputs`, `maps`,
`maurice_control_simple`, `ros2_ws`, `scripts`, `skills`, `sounds`, `systemd`, `udev`,
and `zshrcs`.

## ROS Graph Summary

The first non-interactive ROS probe failed because the SSH shell did not have the ROS
environment on PATH. Sourcing the base ROS Humble environment and the Innate OS install
setup made the graph visible.

Current graph counts from the read-only probe:

| Graph item | Count |
| --- | ---: |
| Nodes | 92 |
| Topics | 147 |
| Services | 530 |
| Actions | 39 |

Node list warnings included duplicate node names, which can have side effects in ROS 2.
Examples included repeated `brain_client_node`, `bt_navigator`, `mode_manager`,
`move_group`, and `skills_action_server` names.

The active graph matches the hardware map in the Linear issue: stereo main camera,
arm camera, depth, point cloud, LiDAR, joint state, battery, Nav2, MoveIt, arm/head,
TTS, and WebRTC-related surfaces are present in the graph.

## Key Topic Metadata

| Topic | Type | Publishers | Subscribers |
| --- | --- | ---: | ---: |
| `/scan` | `sensor_msgs/msg/LaserScan` | 1 | 4 |
| `/mars/main_camera/left/image_raw` | `sensor_msgs/msg/Image` | 1 | 4 |
| `/mars/main_camera/right/image_raw` | `sensor_msgs/msg/Image` | 1 | 2 |
| `/mars/main_camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | 1 | 3 |
| `/mars/main_camera/points` | `sensor_msgs/msg/PointCloud2` | 1 | 4 |
| `/mars/arm/image_raw` | `sensor_msgs/msg/Image` | 1 | 2 |
| `/joint_states` | `sensor_msgs/msg/JointState` | 1 | 3 |
| `/battery_state` | `sensor_msgs/msg/BatteryState` | 1 | 1 |
| `/mars/arm/status` | `maurice_msgs/msg/ArmStatus` | 1 | 0 |
| `/brain/tts` | `std_msgs/msg/String` | 1 | 1 |

`/webrtc/status` was checked as a likely status topic name, but ROS reported it as
unknown. WebRTC-related topics were visible in the broader graph, so the exact status
surface should be discovered from `ros2 topic list -t` before any WebRTC-specific work.

## Read-Only Echo Limitations

Several short one-shot echo attempts timed out or emitted Zenoh discovery warnings.
That does not prove the underlying publishers are broken; it only means these short
ad hoc echo probes were not reliable enough to claim message freshness.

Warnings seen during short probes included:

```text
Unable to connect to a Zenoh router.
Scouting delay elapsed before start conditions are met.
error setting scheduling priority for thread: OS(1)
```

The `innate` CLI still reported DDS as `zenoh active`, and topic metadata showed
publishers for the key hardware streams above.

## Risks And Follow-Ups

1. The robot runtime is dirty on both `/home/jetson1/innate-os` and `/home/jetson1/skills`.
   Any future Symphony task that changes robot behavior should first decide whether to
   preserve, commit, or isolate those existing edits.
2. The arm status topic is publishing, but the Linear issue states servo 2 has an
   overload hardware error and `is_ok` is false. Do not run manipulation commands until
   that condition is checked and cleared.
3. The graph has duplicate node names. For debugging, use fully qualified node names and
   avoid assuming a single instance for duplicated components.
4. Remote Symphony workspaces belong under `/home/jetson1/symphony-workspaces`, while
   local Codex/Symphony workspaces are under `/Users/field/Documents/MarsBot/symphony-workspaces`.
5. For future live tests, start with read-only freshness checks and explicit operator
   approval before any base, arm, head, gripper, TTS, service, or action command.

## Local Symphony Result

The initial Symphony run did successfully reach the robot and collect this inventory,
but failed at the local branch creation step because Linear supplied the generated branch
name `tian-di/mar-1-探索远端的系统`. This follow-up uses the simpler local branch
`mar-1-system-exploration` to avoid that failure mode.
