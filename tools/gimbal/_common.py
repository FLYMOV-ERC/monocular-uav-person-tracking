"""Shared MAVLink connection plumbing for the gimbal tools."""

from __future__ import annotations

import argparse
import os

#: macOS names the Pixhawk's USB CDC device like this. On Linux it is usually
#: ``/dev/ttyACM0`` (USB) or ``/dev/ttyUSB0`` (FTDI adapter); on Windows a COM
#: port such as ``COM5``. A UDP endpoint like ``udp:127.0.0.1:14550`` also works.
DEFAULT_PORT = "/dev/cu.usbmodem01"
DEFAULT_BAUD = 115200


def add_connection_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--port``, ``--baud`` and ``--timeout`` to a parser."""
    parser.add_argument(
        "--port",
        default=DEFAULT_PORT,
        help=(
            "Serial device or MAVLink URL. macOS: /dev/cu.usbmodem01; "
            "Linux: /dev/ttyACM0 or /dev/ttyUSB0; also accepts "
            "udp:127.0.0.1:14550."
        ),
    )
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="Serial baud rate.")
    parser.add_argument(
        "--timeout", type=float, default=8.0, help="Heartbeat timeout, seconds."
    )


def connect(port: str, baud: int, timeout: float = 8.0):
    """Open a MAVLink link and wait for the vehicle's heartbeat.

    Only one program may hold the serial port at a time: close QGroundControl
    (or any other GCS) before running these tools, or the connection will
    silently fail to receive a heartbeat.
    """
    os.environ.setdefault("MAVLINK20", "1")
    os.environ.setdefault("MAVLINK_DIALECT", "common")
    from pymavlink import mavutil

    link = mavutil.mavlink_connection(port, baud=baud)
    heartbeat = link.wait_heartbeat(timeout=timeout)
    if not heartbeat:
        raise RuntimeError(
            f"No HEARTBEAT on {port} at {baud} baud. Close any running ground "
            "control station and check the port and baud rate."
        )
    print(f"Connected to system {link.target_system}, component {link.target_component}")
    return link
