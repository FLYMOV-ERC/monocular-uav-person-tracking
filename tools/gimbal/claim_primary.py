#!/usr/bin/env python3
"""Claim primary control of the gimbal manager, then prove it by moving.

Before ``gimbal_ctrl.py`` can command anything through the manager, the manager
has to accept this process as the *primary* controller.  That handover is the
step that most often fails on a new rig, so it gets its own tool.

What it does:

1. Announce itself as system 255, component 191
   (``MAV_COMP_ID_ONBOARD_COMPUTER``) and emit a periodic HEARTBEAT.  Some
   stacks only grant primary control to a component they have seen beating.
2. Try ``MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE`` in its standard argument form,
   then in the legacy PX4 form, polling ``GIMBAL_MANAGER_STATUS`` after each.
3. If primary control was granted, stream a pitch/yaw command through the
   manager.  If it was not, fall back to commanding the device directly, which
   tells you whether the problem is the manager or the gimbal.

Reads only; writes no parameters.

Example
-------
::

    python tools/gimbal/claim_primary.py --port /dev/ttyACM0 --pitch -90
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
PRIMARY_SYSID = 255


def send_heartbeat(link) -> None:
    from pymavlink import mavutil

    link.mav.heartbeat_send(
        mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
        mavutil.mavlink.MAV_AUTOPILOT_INVALID,
        0,
        0,
        mavutil.mavlink.MAV_STATE_STANDBY,
    )


class HeartbeatPump:
    """Emit a HEARTBEAT at most once a second, whenever ``pump()`` is called."""

    def __init__(self, link, period: float = 0.9):
        self.link = link
        self.period = period
        self._last = 0.0

    def pump(self) -> None:
        now = time.time()
        if now - self._last > self.period:
            send_heartbeat(self.link)
            self._last = now


def request(link, message_id) -> None:
    from pymavlink import mavutil

    link.mav.command_long_send(
        link.target_system or 1,
        1,
        mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE,
        0,
        message_id,
        0, 0, 0, 0, 0, 0,
    )


def _await(link, message_type: str, timeout: float):
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = link.recv_match(type=message_type, blocking=False)
        if message:
            return message
        time.sleep(0.02)
    return None


def info_and_status(link, timeout: float = 1.2):
    from pymavlink import mavutil

    request(link, mavutil.mavlink.MAVLINK_MSG_ID_GIMBAL_MANAGER_INFORMATION)
    info = _await(link, "GIMBAL_MANAGER_INFORMATION", timeout)
    request(link, mavutil.mavlink.MAVLINK_MSG_ID_GIMBAL_MANAGER_STATUS)
    status = _await(link, "GIMBAL_MANAGER_STATUS", timeout)
    return info, status


def wait_ack(link, command, timeout: float = 2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        ack = link.recv_match(type="COMMAND_ACK", blocking=False)
        if ack and getattr(ack, "command", None) == command:
            return getattr(ack, "result", None)
        time.sleep(0.02)
    return None


def is_primary(status, primary_compid) -> bool:
    return bool(
        status
        and getattr(status, "primary_sysid", None) == PRIMARY_SYSID
        and getattr(status, "primary_compid", None) == primary_compid
    )


def stream_manager_pitchyaw(link, sysid, compid, device_id, pitch, yaw, secs, hz):
    period = 1.0 / float(hz)
    deadline = time.time() + secs
    count = 0
    while time.time() < deadline:
        link.mav.gimbal_manager_set_pitchyaw_send(
            target_system=sysid,
            target_component=compid,
            flags=0,
            gimbal_device_id=int(device_id),
            pitch=float(pitch),
            yaw=float(yaw),
            pitch_rate=0.0,
            yaw_rate=0.0,
        )
        count += 1
        time.sleep(period)
    print(f"GIMBAL_MANAGER_SET_PITCHYAW: sent {count} messages")


def stream_device_attitude(link, sysid, gimbal_compid, pitch, yaw, secs, hz):
    def euler_to_quat(roll, pitch_rad, yaw_rad):
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch_rad / 2), math.sin(pitch_rad / 2)
        cy, sy = math.cos(yaw_rad / 2), math.sin(yaw_rad / 2)
        return (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )

    q = euler_to_quat(0.0, math.radians(pitch), math.radians(yaw))
    period = 1.0 / float(hz)
    deadline = time.time() + secs
    count = 0
    while time.time() < deadline:
        link.mav.gimbal_device_set_attitude_send(
            target_system=sysid,
            target_component=int(gimbal_compid),
            flags=0,
            q=q,
            angular_velocity_x=float("nan"),
            angular_velocity_y=float("nan"),
            angular_velocity_z=float("nan"),
        )
        count += 1
        time.sleep(period)
    print(f"GIMBAL_DEVICE_SET_ATTITUDE: sent {count} messages")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Claim gimbal-manager primary control and verify it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_connection_arguments(parser)
    parser.add_argument("--pitch", type=float, default=-90.0, help="Pitch, degrees.")
    parser.add_argument("--yaw", type=float, default=0.0, help="Yaw, degrees.")
    parser.add_argument("--secs", type=float, default=3.0, help="Streaming duration.")
    parser.add_argument("--hz", type=int, default=15, help="Streaming rate.")
    parser.add_argument(
        "--wait", type=float, default=3.0, help="Seconds to keep retrying the handover."
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    # Imported after argument parsing so that --help works without pymavlink.
    from pymavlink import mavutil

    link = connect(args.port, args.baud, args.timeout)
    sysid = link.target_system or 1
    compid = 1  # autopilot / gimbal manager
    primary_compid = mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER  # 191

    link.mav.srcSystem = PRIMARY_SYSID
    link.mav.srcComponent = primary_compid
    heartbeat = HeartbeatPump(link)
    heartbeat.pump()

    info, status = info_and_status(link)
    device_id = getattr(info, "gimbal_device_id", 154) if info else 154
    print(f"Manager advertises device_id={device_id}, cap_flags="
          f"{getattr(info, 'cap_flags', None)}")
    if status:
        print(
            "Initial primary: "
            f"({getattr(status, 'primary_sysid', None)},"
            f"{getattr(status, 'primary_compid', None)})"
        )

    # Form A: the standard argument order.
    heartbeat.pump()
    link.mav.command_long_send(
        sysid,
        compid,
        mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
        0,
        float(device_id),
        PRIMARY_SYSID,
        primary_compid,
        0, 0, 0, 0,
    )
    print(
        "CONFIGURE (form A) ack:",
        wait_ack(link, mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE),
    )
    heartbeat.pump()
    time.sleep(0.2)
    heartbeat.pump()
    _, status = info_and_status(link)

    # Form B: the legacy PX4 argument order.
    if not is_primary(status, primary_compid):
        heartbeat.pump()
        link.mav.command_long_send(
            sysid,
            compid,
            mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
            0,
            -2,
            primary_compid,
            0, 0, 0, 0,
            float(device_id),
        )
        print(
            "CONFIGURE (form B) ack:",
            wait_ack(link, mavutil.mavlink.MAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE),
        )
        heartbeat.pump()
        time.sleep(0.2)
        heartbeat.pump()
        _, status = info_and_status(link)

    # Some stacks only update the primary after a few stable heartbeats.
    deadline = time.time() + args.wait
    while not is_primary(status, primary_compid) and time.time() < deadline:
        heartbeat.pump()
        _, status = info_and_status(link)

    if not is_primary(status, primary_compid):
        print(
            "Primary control was NOT granted. Falling back to a direct device "
            "command so you can tell the manager apart from the gimbal."
        )
        gimbal_comp = None
        deadline = time.time() + 2.0
        while time.time() < deadline:
            message = link.recv_match(type="HEARTBEAT", blocking=False)
            if message and getattr(message, "type", None) == MAV_TYPE_GIMBAL:
                gimbal_comp = (
                    message.get_srcComponent()
                    if hasattr(message, "get_srcComponent")
                    else message._header.srcComponent
                )
                break
            heartbeat.pump()
            time.sleep(0.02)
        if gimbal_comp is None:
            print("No gimbal HEARTBEAT either; check power and wiring.")
            return 1
        stream_device_attitude(
            link, sysid, gimbal_comp, args.pitch, args.yaw, args.secs, args.hz
        )
        return 1

    print(f"Primary control granted to ({PRIMARY_SYSID},{primary_compid}). Moving.")
    stream_manager_pitchyaw(
        link, sysid, compid, device_id, args.pitch, args.yaw, args.secs, args.hz
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
