#!/usr/bin/env python3
"""Read-only troubleshooting dump for a MAVLink gimbal rig.

Start here when the gimbal does not move.  In order it:

1. requests the full parameter list and prints everything matching ``MNT_``,
   ``GIMBAL_`` or ``CAM_``;
2. listens for a few seconds and reports which gimbal-related MAVLink messages
   arrive;
3. lists the systems and components that are heartbeating on the link;
4. sends one ``MAV_CMD_DO_MOUNT_CONTROL`` and reports the acknowledgement,
   which distinguishes "command unsupported" from "command rejected" from
   "nothing is listening";
5. sends one ``GIMBAL_MANAGER_SET_ATTITUDE`` as an alternative path.

This tool writes no parameters.  The two commands it sends are motion commands,
not configuration, but they *can* move the camera: keep hands clear.

Example
-------
::

    python tools/gimbal/diagnose.py --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import add_connection_arguments, connect  # noqa: E402


def dump_parameters(link, listen_s: float, max_shown: int) -> None:
    print("\n1. Gimbal-related parameters (MNT_*, GIMBAL_*, CAM_*)")
    link.mav.param_request_list_send(link.target_system, link.target_component)
    time.sleep(2.0)

    found = []
    deadline = time.time() + listen_s
    while time.time() < deadline:
        message = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if message is None:
            break
        name = message.param_id.strip("\x00")
        if any(prefix in name for prefix in ("MNT", "GIMBAL", "CAM")):
            found.append(f"   {name} = {message.param_value}")

    if found:
        for line in found[:max_shown]:
            print(line)
        if len(found) > max_shown:
            print(f"   ... and {len(found) - max_shown} more")
    else:
        print("   none found")


def listen_for_messages(link, listen_s: float) -> None:
    print(f"\n2. Gimbal MAVLink traffic over {listen_s:.0f} s")
    seen = []
    deadline = time.time() + listen_s
    while time.time() < deadline:
        message = link.recv_match(blocking=False)
        if message:
            kind = message.get_type()
            if any(token in kind for token in ("GIMBAL", "MOUNT", "ATTITUDE")):
                if kind not in seen:
                    seen.append(kind)
                    print(f"   received: {kind}")
        time.sleep(0.05)
    if not seen:
        print("   no gimbal messages seen")


def list_components(link, listen_s: float) -> None:
    print(f"\n3. Components heartbeating over {listen_s:.0f} s")
    seen = set()
    deadline = time.time() + listen_s
    while time.time() < deadline:
        message = link.recv_match(type="HEARTBEAT", blocking=False)
        if message:
            key = (message.get_srcSystem(), message.get_srcComponent())
            if key not in seen:
                seen.add(key)
                print(
                    f"   system {key[0]}, component {key[1]}, "
                    f"MAV_TYPE {message.type}"
                )
        time.sleep(0.05)
    if not seen:
        print("   none")


def try_mount_control(link, pitch_deg: float) -> None:
    from pymavlink import mavutil

    print(f"\n4. MAV_CMD_DO_MOUNT_CONTROL at pitch {pitch_deg} deg")
    link.mav.command_long_send(
        link.target_system,
        1,
        mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL,
        0,
        pitch_deg * 100,
        0,
        0,
        0,
        0,
        0,
        mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING,
    )
    deadline = time.time() + 3.0
    while time.time() < deadline:
        ack = link.recv_match(type="COMMAND_ACK", blocking=True, timeout=1)
        if ack and ack.command == mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL:
            results = {
                mavutil.mavlink.MAV_RESULT_ACCEPTED: "accepted",
                mavutil.mavlink.MAV_RESULT_UNSUPPORTED: "UNSUPPORTED by this firmware",
                mavutil.mavlink.MAV_RESULT_TEMPORARILY_REJECTED: "temporarily rejected",
            }
            print(
                f"   ack result {ack.result}: "
                f"{results.get(ack.result, 'failed')}"
            )
            return
    print("   no acknowledgement (timeout)")


def try_manager_set_attitude(link, gimbal_compid: int) -> None:
    print(f"\n5. GIMBAL_MANAGER_SET_ATTITUDE to component {gimbal_compid}")
    link.mav.gimbal_manager_set_attitude_send(
        link.target_system,
        gimbal_compid,
        0,  # flags
        0,  # gimbal_device_id
        [1.0, 0.0, 0.0, 0.0],  # identity quaternion: point forward
        float("nan"),
        float("nan"),
        float("nan"),
    )
    time.sleep(2.0)
    ack = link.recv_match(type="COMMAND_ACK", blocking=True, timeout=2)
    print(f"   ack: {ack.result}" if ack else "   no acknowledgement")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only diagnostics for a MAVLink gimbal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_connection_arguments(parser)
    parser.add_argument(
        "--listen", type=float, default=5.0, help="Seconds spent listening per step."
    )
    parser.add_argument(
        "--max-params", type=int, default=20, help="Parameters printed at most."
    )
    parser.add_argument(
        "--gimbal-compid",
        type=int,
        default=154,
        help="Component id used in step 5 (SIYI rigs typically use 154).",
    )
    parser.add_argument(
        "--pitch", type=float, default=-45.0, help="Pitch commanded in step 4."
    )
    parser.add_argument(
        "--no-commands",
        action="store_true",
        help="Skip steps 4 and 5, so nothing is commanded to move.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    link = connect(args.port, args.baud, args.timeout)

    print("=" * 60)
    print("GIMBAL DIAGNOSTICS")
    print("=" * 60)

    dump_parameters(link, args.listen, args.max_params)
    listen_for_messages(link, args.listen)
    list_components(link, min(args.listen, 3.0))
    if not args.no_commands:
        try_mount_control(link, args.pitch)
        try_manager_set_attitude(link, args.gimbal_compid)

    print("\n" + "=" * 60)
    print("If nothing responded, check in this order:")
    print("  1. MNT_TYPE is set (tools/gimbal/check_mnt_type.py)")
    print("  2. MNT_MODE_IN / MNT_MODE_OUT match the gimbal's protocol")
    print("  3. the gimbal has its own power supply")
    print("  4. the physical serial link between gimbal and autopilot")
    print("  5. some firmwares only drive the mount when the vehicle is armed")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
