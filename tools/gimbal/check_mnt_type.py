#!/usr/bin/env python3
"""Read ``MNT_TYPE`` from the autopilot and decode it.

The smallest and most useful of the gimbal tools: if ``MNT_TYPE`` is 0, the
autopilot does not believe a gimbal exists and every mount command will be
ignored, which is the single most common cause of "the gimbal does not move".

Read-only; writes nothing.

Example
-------
::

    python tools/gimbal/check_mnt_type.py --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import add_connection_arguments, connect  # noqa: E402

#: ArduPilot's MNT_TYPE enumeration. PX4 uses MNT_MODE_IN / MNT_MODE_OUT
#: instead, so an autopilot that has no MNT_TYPE at all is not necessarily
#: misconfigured.
MOUNT_TYPES = {
    0: "none (no gimbal configured)",
    1: "Servo",
    2: "3DR Solo",
    3: "Alexmos Serial",
    4: "SToRM32 MAVLink",
    5: "SToRM32 Serial",
    6: "Gremsy",
    7: "BrushlessPWM",
    8: "Siyi",
}


def read_parameter(link, name: str, timeout: float = 3.0):
    link.mav.param_request_read_send(
        link.target_system, link.target_component, name.encode("utf-8"), -1
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = link.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if message and message.param_id.strip("\x00") == name:
            return message.param_value
    return None


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read and decode the autopilot's MNT_TYPE parameter.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_connection_arguments(parser)
    parser.add_argument(
        "--param", default="MNT_TYPE", help="Parameter to read and decode."
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    link = connect(args.port, args.baud, args.timeout)

    value = read_parameter(link, args.param)
    if value is None:
        print(f"Could not read {args.param}.")
        print(
            "The parameter may not exist on this firmware (PX4 uses "
            "MNT_MODE_IN / MNT_MODE_OUT rather than MNT_TYPE). Run "
            "tools/gimbal/diagnose.py to list every MNT_* parameter present."
        )
        return 1

    mount_type = int(value)
    print(f"{args.param} = {mount_type}  ->  "
          f"{MOUNT_TYPES.get(mount_type, f'unknown ({mount_type})')}")

    if mount_type == 0:
        print(
            "\nNo gimbal is configured, so mount commands will be ignored.\n"
            "Set the parameter to match your hardware (4 = SToRM32 MAVLink, "
            "8 = Siyi, ...) in your ground control station or with\n"
            "  python tools/gimbal/set_params.py --set MNT_TYPE=<n> --yes\n"
            "and reboot the autopilot. Read the warning at the top of "
            "set_params.py first: it writes persistent configuration."
        )
        return 1

    print(
        "\nA mount type is configured. If the gimbal still does not respond, "
        "check the physical link, the gimbal's own power, and "
        "MNT_MODE_IN / MNT_MODE_OUT."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
