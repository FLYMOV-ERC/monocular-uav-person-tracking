#!/usr/bin/env python3
"""WRITE gimbal (MNT_*) parameters to the flight controller. Use with care.

.. warning::

   **This script modifies the flight controller's persistent configuration.**
   Every other tool in ``tools/gimbal/`` only reads; this one issues
   ``PARAM_SET`` and the new values survive a reboot.  Changing ``MNT_*``
   parameters alters how the autopilot drives the camera mount, and a wrong
   value can leave the gimbal uncommandable until you put the old one back.

   Before running it:

   * back up the full parameter list (QGroundControl: *Vehicle Setup ->
     Parameters -> Tools -> Save to file*),
   * make sure the vehicle is **disarmed, on the ground, with propellers
     removed**,
   * close QGroundControl so it does not fight for the serial port,
   * run ``check_mnt_type.py`` and ``diagnose.py`` first to see what is
     currently set.

   Nothing is written unless you pass ``--yes``.  Without it the script prints
   the parameters it *would* write and exits.

The defaults below are the values the TU Berlin rig needed for a SIYI A8 mini
talking MAVLink Gimbal v2 to a PX4 autopilot.  They are recorded here because
this is otherwise undocumented tribal knowledge -- not because they are right
for every airframe.  Check them against your own autopilot's parameter
reference before use.

After writing, the script optionally exercises the mount with
``MAV_CMD_DO_MOUNT_CONTROL`` so you can see whether the gimbal responds.

Example
-------
::

    python tools/gimbal/set_params.py --port /dev/ttyACM0            # dry run
    python tools/gimbal/set_params.py --port /dev/ttyACM0 --yes      # writes
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import add_connection_arguments, connect  # noqa: E402

#: (name, value, comment). See the warning above: verify against your autopilot.
DEFAULT_PARAMETERS = [
    ("MNT_MODE_IN", 0, "input: 0 = MAVLink, -1 = RC, 4 = GPS point"),
    ("MNT_MODE_OUT", 2, "output: 0 = AUX, 1 = MAVLink gimbal v1, 2 = gimbal v2"),
    ("MNT_MAV_SYSID", 1, "MAVLink system id of the vehicle"),
    ("MNT_MAV_COMPID", 154, "component id of the gimbal device"),
    ("MNT_DO_STAB", 0, "0 = no extra stabilisation (the gimbal does its own)"),
]


def set_parameter(link, name: str, value: float, timeout: float = 3.0) -> bool:
    """Send a PARAM_SET and wait for the autopilot's PARAM_VALUE confirmation."""
    from pymavlink import mavutil

    print(f"  writing {name} = {value}")
    link.mav.param_set_send(
        link.target_system,
        link.target_component,
        name.encode("utf-8"),
        float(value),
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if message and message.param_id.strip("\x00") == name:
            print(f"    confirmed: {name} = {message.param_value}")
            return True
    print(f"    TIMEOUT: no confirmation for {name}")
    return False


def mount_control(link, pitch_deg: float, roll_deg: float, yaw_deg: float) -> None:
    """Point the mount with MAV_CMD_DO_MOUNT_CONTROL (centidegrees)."""
    from pymavlink import mavutil

    print(f"  MOUNT_CONTROL pitch={pitch_deg} roll={roll_deg} yaw={yaw_deg}")
    link.mav.command_long_send(
        link.target_system,
        1,
        mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL,
        0,
        pitch_deg * 100,
        roll_deg * 100,
        yaw_deg * 100,
        0,
        0,
        0,
        mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING,
    )
    ack = link.recv_match(type="COMMAND_ACK", blocking=True, timeout=2)
    if ack and ack.command == mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL:
        print("    accepted" if ack.result == 0 else f"    rejected (result={ack.result})")
    else:
        print("    no acknowledgement")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "WRITE MNT_* gimbal parameters to the flight controller. "
            "Dry run unless --yes is given."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "This tool changes persistent autopilot configuration. Back up your "
            "parameters and remove the propellers before using it."
        ),
    )
    add_connection_arguments(parser)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Actually write the parameters. Without this flag nothing is sent.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Write this parameter instead of the built-in defaults. Repeatable.",
    )
    parser.add_argument(
        "--test-move",
        action="store_true",
        help="After writing, sweep the mount to -45, -90 and back to 0 degrees.",
    )
    return parser.parse_args(argv)


def resolve_parameters(args: argparse.Namespace):
    if not args.set:
        return [(name, value) for name, value, _ in DEFAULT_PARAMETERS]
    parameters = []
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        parameters.append((name.strip(), float(value)))
    return parameters


def main(argv=None) -> int:
    args = parse_args(argv)
    parameters = resolve_parameters(args)

    print("Parameters to write:")
    comments = {name: comment for name, _, comment in DEFAULT_PARAMETERS}
    for name, value in parameters:
        suffix = f"   # {comments[name]}" if name in comments else ""
        print(f"  {name} = {value}{suffix}")

    if not args.yes:
        print(
            "\nDry run: nothing was written. Re-run with --yes to apply these "
            "values to the flight controller."
        )
        return 0

    link = connect(args.port, args.baud, args.timeout)
    print("\nWriting parameters:")
    failures = 0
    for name, value in parameters:
        if not set_parameter(link, name, value):
            failures += 1
        time.sleep(0.5)

    if args.test_move:
        print("\nExercising the mount:")
        time.sleep(2.0)
        for pitch in (-45.0, -90.0, 0.0):
            mount_control(link, pitch, 0.0, 0.0)
            time.sleep(3.0)

    print("\nDone.")
    if failures:
        print(f"{failures} parameter(s) were not confirmed.")
    print(
        "If the gimbal still does not move: power-cycle the autopilot, check "
        "that the gimbal has its own power, verify the physical link, and "
        "confirm MNT_TYPE with tools/gimbal/check_mnt_type.py."
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
