# Gimbal bring-up (SIYI A8 mini over MAVLink)

Camera-rig tooling from the TU Berlin research stay. These five scripts are not
part of the perception pipeline and nothing in `src/uavtrack` imports them; they
are kept here because bringing a MAVLink gimbal up is otherwise undocumented
tribal knowledge, and because the camera pose the tracker conditions on only
means anything if the mount is actually where you think it is.

They talk to a **PX4 or ArduPilot autopilot** over a serial link using
[pymavlink](https://github.com/ArduPilot/pymavlink), with the gimbal reached
through the autopilot's mount interface.

> **The flights of Chapter 6 did not use this gimbal.** The camera that produced
> the tracking results was rigidly mounted — 0.21 m below the body origin,
> pitched 10 degrees down, fixed (see `docs/conventions.md`). This directory is
> equipment work that ran alongside, not the configuration behind the results.

## Safety

- **`set_params.py` writes persistent flight-controller parameters.** Every
  other script here only reads. Back up your full parameter set before running
  it, and read the warning in its docstring.
- Run all of these with the vehicle **disarmed, on the ground, propellers
  removed**. `gimbal_ctrl.py`, `claim_primary.py` and `diagnose.py` command the
  camera to move; keep hands and cables clear of the gimbal.
- **Close QGroundControl** (or any other ground station) first. Only one program
  can hold the serial port, and a GCS also competes for gimbal-manager primary
  control.

## Install

```bash
pip install pymavlink
```

## The scripts, in the order you would use them

| Script | Writes? | What it does |
|---|---|---|
| `check_mnt_type.py` | no | Reads `MNT_TYPE` and decodes it. Start here: if it is 0, the autopilot does not know a gimbal exists and every command is ignored. |
| `diagnose.py` | no | Dumps every `MNT_*` / `GIMBAL_*` / `CAM_*` parameter, lists heartbeating components, shows which gimbal messages arrive, and tries one mount command so you can read the acknowledgement. |
| `set_params.py` | **yes** | Writes the `MNT_*` parameters. Dry run unless `--yes` is given. |
| `claim_primary.py` | no | Claims gimbal-manager primary control for this process (`MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE`), tries both the standard and the legacy PX4 argument forms, and falls back to a direct device command if the handover fails. |
| `gimbal_ctrl.py` | no | Points the gimbal. Streams `GIMBAL_MANAGER_SET_PITCHYAW` through the manager, or `GIMBAL_DEVICE_SET_ATTITUDE` straight to the device with `--device-direct`. |

Every script takes `--port` and `--baud`:

- macOS: `/dev/cu.usbmodem01` (the default)
- Linux: `/dev/ttyACM0` (USB CDC) or `/dev/ttyUSB0` (FTDI adapter)
- Windows: `COM5` and friends
- Also accepts a MAVLink URL such as `udp:127.0.0.1:14550`

## PX4 configuration this rig needed

Recorded because it is what worked on the TU Berlin airframe with a SIYI A8
mini, not because it is universally correct. Check each against your own
autopilot's parameter reference before writing it.

| Parameter | Value | Meaning |
|---|---|---|
| `MNT_MODE_IN` | `0` | Input protocol: MAVLink. (`-1` = RC, `4` = GPS point.) |
| `MNT_MODE_OUT` | `2` | Output protocol: MAVLink Gimbal Protocol v2. |
| `MNT_MAV_SYSID` | `1` | MAVLink system ID of the vehicle. |
| `MNT_MAV_COMPID` | `154` | Component ID the gimbal device announces. |
| `MNT_DO_STAB` | `0` | No extra autopilot stabilisation — the gimbal stabilises itself. |

On the gimbal device (component 154) the `set_att_en` setting must be enabled
for it to accept attitude commands.

Reboot the autopilot after changing these.

## Typical failure modes

**No HEARTBEAT.** A ground station still holds the port, or the port/baud is
wrong. Close QGroundControl and re-check `--port`.

**`MNT_TYPE = 0`** (ArduPilot). The autopilot does not believe a gimbal is
attached. Set it to match the hardware and reboot.

**Commands acknowledged but nothing moves.** Usually power: the A8 mini needs
its own supply, not just the autopilot's signal line. Also check the physical
serial link, and note that some firmwares only drive the mount when the vehicle
is armed.

**`MAV_RESULT_UNSUPPORTED`.** The firmware does not implement the command you
sent. Try the other path — manager versus device-direct — with
`gimbal_ctrl.py --device-direct`.

**Primary control never granted.** `claim_primary.py` emits a periodic
HEARTBEAT as system 255 / component 191 while it asks, because some stacks only
hand over to a component they have seen beating. If it still fails but the
direct device command moves the camera, the problem is the manager, not the
gimbal.
