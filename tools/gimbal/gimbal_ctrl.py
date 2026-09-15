#!/usr/bin/env python3
"""Point a SIYI A8 mini gimbal over MAVLink (Gimbal Protocol v2).

Two command paths are implemented:

*Through the gimbal manager* (default).  Claim primary control with
``MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE``, then stream
``GIMBAL_MANAGER_SET_PITCHYAW``.  This is the path the autopilot expects and the
one that works on a correctly configured PX4 vehicle.

*Directly to the device* (``--device-direct``).  Send
``GIMBAL_DEVICE_SET_ATTITUDE`` straight to the gimbal's component ID, bypassing
the manager.  Useful for diagnosing a rig where the manager refuses to hand over
primary control.

This script only *reads* parameters; it never writes any.  See ``set_params.py``
for the tool that does, and this directory's README for the PX4 setup.

Example
-------
::

    python tools/gimbal/gimbal_ctrl.py --port /dev/ttyACM0 --pitch -90 --yaw 0
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import add_connection_arguments, connect  # noqa: E402

MAV_TYPE_GIMBAL = 26


def euler_to_quat(roll: float, pitch: float, yaw: float):
    """Convert roll/pitch/yaw (radians) to a quaternion ``(x, y, z, w)``."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (x, y, z, w)


def find_gimbal_component(link, timeout: float = 3.0):
    """Look for a HEARTBEAT of type GIMBAL and return its component ID.

    On SIYI rigs this is usually 154.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = link.recv_match(type="HEARTBEAT", blocking=False)
        if message and getattr(message, "type", None) == MAV_TYPE_GIMBAL:
            return (
                message.get_srcComponent()
                if hasattr(message, "get_srcComponent")
                else message._header.srcComponent
            )
        time.sleep(0.02)
    return None


def request_message(link, sysid, compid, message_id):
    from pymavlink import mavutil

    try:
        link.mav.command_long_send(
            sysid,
            compid,
            mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE,
            0,
            message_id,
            0, 0, 0, 0, 0, 0,
        )
    except Exception:  # pragma: no cover - some stacks reject the request
        pass


def wait_for(link, message_type: str, timeout: float = 1.2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = link.recv_match(type=message_type, blocking=False)
        if message:
            return message
        time.sleep(0.02)
    return None


def manager_info_and_status(link, sysid, compid, timeout: float = 1.2):
    """Request and collect GIMBAL_MANAGER_INFORMATION and _STATUS."""
    from pymavlink import mavutil

    request_message(
        link, sysid, compid, mavutil.mavlink.MAVLINK_MSG_ID_GIMBAL_MANAGER_INFORMATION
    )
    info = wait_for(link, "GIMBAL_MANAGER_INFORMATION", timeout)
    request_message(
        link, sysid, compid, mavutil.mavlink.MAVLINK_MSG_ID_GIMBAL_MANAGER_STATUS
    )
    status = wait_for(link, "GIMBAL_MANAGER_STATUS", timeout)
    return info, status


def wait_ack(link, command, timeout: float = 2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        ack = link.recv_match(type="COMMAND_ACK", blocking=False)
        if ack and getattr(ack, "command", None) == command:
            return getattr(ack, "result", None)
        time.sleep(0.02)
    return None


def take_primary_control(link, sysid, compid, device_id, primary_sys, primary_comp):
    """Ask the gimbal manager to make us the primary controller."""
    from pymavlink import mavutil

    link.mav.command_long_send(
        sysid,
        compid,
        mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
        0,
        float(device_id),
        float(primary_sys),
        float(primary_comp),
        0, 0, 0, 0,
    )
    result = wait_ack(link, mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE)
    print(f"CONFIGURE ack: {result}")
    return result


def stream_manager_pitchyaw(
    link, sysid, compid, device_id, pitch_deg, yaw_deg, hz=15, secs=2.0, flags=0
):
    """Stream GIMBAL_MANAGER_SET_PITCHYAW for ``secs`` seconds."""
    period = 1.0 / float(hz)
    deadline = time.time() + secs
    count = 0
    while time.time() < deadline:
        link.mav.gimbal_manager_set_pitchyaw_send(
            target_system=sysid,
            target_component=compid,
            flags=int(flags),
            gimbal_device_id=int(device_id),
            pitch=float(pitch_deg),
            yaw=float(yaw_deg),
            pitch_rate=0.0,
            yaw_rate=0.0,
        )
        count += 1
        time.sleep(period)
    print(f"GIMBAL_MANAGER_SET_PITCHYAW: sent {count} messages")


def command_manager_pitchyaw(link, sysid, compid, device_id, pitch_deg, yaw_deg):
    """Single COMMAND_LONG pitch/yaw. Some firmwares reject it; that is fine."""
    from pymavlink import mavutil

    link.mav.command_long_send(
        sysid,
        compid,
        mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
        0,
        float(pitch_deg),
        float(yaw_deg),
        0.0,
        0.0,
        float(device_id),
        0,
        0,
    )
    result = wait_ack(link, mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW)
    print(f"PITCHYAW ack: {result}")
    return result


def stream_device_attitude(
    link, sysid, gimbal_compid, pitch_deg, yaw_deg, hz=15, secs=2.0, flags=0
):
    """Stream GIMBAL_DEVICE_SET_ATTITUDE straight to the gimbal device."""
    q = euler_to_quat(0.0, math.radians(pitch_deg), math.radians(yaw_deg))
    period = 1.0 / float(hz)
    deadline = time.time() + secs
    count = 0
    while time.time() < deadline:
        link.mav.gimbal_device_set_attitude_send(
            target_system=sysid,
            target_component=int(gimbal_compid),
            flags=int(flags),
            q=(q[0], q[1], q[2], q[3]),
            angular_velocity_x=float("nan"),
            angular_velocity_y=float("nan"),
            angular_velocity_z=float("nan"),
        )
        count += 1
        time.sleep(period)
    print(f"GIMBAL_DEVICE_SET_ATTITUDE: sent {count} messages")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Command a SIYI A8 mini gimbal over MAVLink (Gimbal v2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_connection_arguments(parser)
    parser.add_argument(
        "--pitch", type=float, default=-90.0, help="Pitch, degrees (negative looks down)."
    )
    parser.add_argument("--yaw", type=float, default=0.0, help="Yaw, degrees.")
    parser.add_argument("--hz", type=int, default=15, help="Streaming rate.")
    parser.add_argument("--secs", type=float, default=3.0, help="Streaming duration.")
    parser.add_argument(
        "--no-command-long",
        action="store_true",
        help="Do not send the one-shot COMMAND_LONG pitch/yaw, only the stream.",
    )
    parser.add_argument(
        "--device-direct",
        action="store_true",
        help="Bypass the gimbal manager and talk to the device directly.",
    )
    parser.add_argument(
        "--gimbal-device-id",
        type=int,
        default=None,
        help="Force the gimbal_device_id used with the manager. Defaults to the "
        "value the manager advertises.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # Imported after argument parsing so that --help works without pymavlink.
    from pymavlink import mavutil

    link = connect(args.port, args.baud, args.timeout)

    sysid = link.target_system or 1
    compid = 1  # autopilot / gimbal manager

    # Identify ourselves as an onboard computer; this is what the manager
    # arbitrates control against.
    link.mav.srcSystem = 255
    link.mav.srcComponent = mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER  # 191

    gimbal_compid = find_gimbal_component(link)
    if gimbal_compid:
        print(f"Gimbal device component id: {gimbal_compid}")
    else:
        print("Warning: no gimbal HEARTBEAT (type 26) seen; continuing anyway.")

    info, status = manager_info_and_status(link, sysid, compid)
    advertised_id = None
    if info is not None:
        advertised_id = getattr(info, "gimbal_device_id", None)
    if advertised_id is None and status is not None:
        advertised_id = getattr(status, "gimbal_device_id", None)

    if info is not None:
        print("GIMBAL_MANAGER_INFORMATION:", info.to_dict())
    if status is not None:
        print(
            "GIMBAL_MANAGER_STATUS: primary=("
            f"{getattr(status, 'primary_sysid', None)},"
            f"{getattr(status, 'primary_compid', None)}) "
            f"device_id={getattr(status, 'gimbal_device_id', None)} "
            f"flags={getattr(status, 'flags', None)}"
        )

    if args.gimbal_device_id is not None:
        device_id = args.gimbal_device_id
    elif advertised_id is not None:
        device_id = advertised_id
    else:
        device_id = 154 if gimbal_compid else 1
    if device_id not in (0, 1, 2, 3, 4, 5, 6, 154):
        # 0 is the broadcast id and is widely accepted.
        device_id = 0
    print(f"Using gimbal_device_id = {device_id}")

    if args.device_direct:
        if not gimbal_compid:
            raise SystemExit(
                "No gimbal component id found; --device-direct needs the "
                "gimbal's HEARTBEAT."
            )
        stream_device_attitude(
            link,
            sysid,
            gimbal_compid,
            args.pitch,
            args.yaw,
            hz=args.hz,
            secs=args.secs,
        )
        return 0

    take_primary_control(
        link,
        sysid,
        compid,
        device_id,
        primary_sys=255,
        primary_comp=mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER,
    )
    _, status = manager_info_and_status(link, sysid, compid)
    if status is not None:
        print(
            "After CONFIGURE: primary=("
            f"{getattr(status, 'primary_sysid', None)},"
            f"{getattr(status, 'primary_compid', None)})"
        )

    stream_manager_pitchyaw(
        link, sysid, compid, device_id, args.pitch, args.yaw, hz=args.hz, secs=args.secs
    )
    if not args.no_command_long:
        command_manager_pitchyaw(link, sysid, compid, device_id, args.pitch, args.yaw)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
