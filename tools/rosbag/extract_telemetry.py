#!/usr/bin/env python3
"""Build ``telemetry_sync.json`` from a ROS 2 bag, without installing ROS.

This is the navigation branch of the pipeline (Figure 6.1) reduced to its
essentials: pure ``sqlite3`` plus ``struct``. A rosbag2 ``.db3`` is an ordinary
SQLite database, so the two topics the tracker needs can be read and decoded
directly, on any machine, with no ROS 2 and no third-party bag library.

Topics decoded (both overridable on the command line):

* ``/fmu/out/distance_sensor`` -- PX4 rangefinder, gives altitude above ground.
* ``/kiss/aspnpvt``            -- the navigation solution: ENU position,
  velocity and body-to-world attitude quaternion.

Output contract
---------------
Two files. ``telemetry_raw.json`` holds every navigation sample with its own
timestamp. ``--output`` (conventionally ``telemetry_sync.json``) holds one entry
per *video frame*, obtained by matching each frame timestamp to the nearest
navigation sample:

.. code-block:: json

    [{"frame_id": 0,
      "timestamp": 1762520379.5999825,
      "telemetry": {"altitude_agl": 0.188,
                    "position_enu": {"x": ..., "y": ..., "z": ...},
                    "velocity_enu": {"x": ..., "y": ..., "z": ...},
                    "quaternion":   {"x": ..., "y": ..., "z": ..., "w": ...},
                    "roll": ..., "pitch": ..., "yaw": ...}}]

That file is what ``uavtrack.telemetry.TelemetryPoseProvider``,
``scripts/track_multi_target.py`` and ``scripts/track_single_target.py`` all
read, so its shape is a contract rather than an implementation detail. The
quaternion is in ``x, y, z, w`` order and rotates body to world; the frame is
ENU (see ``docs/conventions.md``). A sample is committed under
``data/telemetry/``.

Without ``--timestamps`` the synchronisation step is skipped and the combined
samples are written out as they are.

Example
-------
::

    python tools/rosbag/extract_telemetry.py \
        --bag /path/to/rosbag_dir \
        --timestamps frame_timestamps.json \
        --output telemetry_sync.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_ALTITUDE_TOPIC = "/fmu/out/distance_sensor"
DEFAULT_STATE_TOPIC = "/kiss/aspnpvt"


@dataclass
class AltitudeSample:
    timestamp_ns: int
    altitude_agl: float


@dataclass
class StateSample:
    timestamp_ns: int
    position_enu: Tuple[float, float, float]
    quaternion_xyzw: Tuple[float, float, float, float]
    velocity_enu: Tuple[float, float, float]


def align(offset: int, alignment: int) -> int:
    """Align an offset to the next multiple of `alignment`."""
    remainder = offset % alignment
    if remainder:
        offset += alignment - remainder
    return offset


def find_db_path(bag_path: Path) -> Path:
    """Resolve a ROS2 bag path to the underlying SQLite database file."""
    if bag_path.is_file():
        if bag_path.suffix != ".db3":
            raise ValueError(f"Expected a .db3 file, got: {bag_path}")
        return bag_path

    if not bag_path.exists():
        raise FileNotFoundError(f"Bag path not found: {bag_path}")

    db_files = sorted(bag_path.glob("*.db3"))
    if not db_files:
        raise FileNotFoundError(f"No .db3 files found inside {bag_path}")
    if len(db_files) > 1:
        print(f"Warning: multiple .db3 files found in {bag_path}, "
              f"using {db_files[0].name}")
    return db_files[0]


def decode_distance_sensor(data: bytes) -> float:
    """
    Decode PX4 DistanceSensor message and return `current_distance` in metres.
    """
    # Skip 4 byte CDR header
    payload = data[4:]

    # Layout (little-endian):
    #   uint64 timestamp
    #   uint32 flags (unused)
    #   float32 min_distance
    #   float32 max_distance
    #   float32 current_distance
    current_distance = struct.unpack_from("<f", payload, 20)[0]
    return float(current_distance)


def decode_aspnpvt(data: bytes) -> StateSample:
    """
    Decode KISS ASPN position/velocity/attitude measurement.

    The message layout matches a stamped transform followed by pose & twist
    information similar to nav_msgs/Odometry. Only the essentials required by
    the tracker (position, quaternion, velocity) are extracted here.
    """
    offset = 0
    payload = data[4:]  # skip CDR header

    # Header stamp
    sec = struct.unpack_from("<i", payload, offset)[0]
    offset += 4
    nanosec = struct.unpack_from("<I", payload, offset)[0]
    offset += 4
    timestamp_ns = int(sec) * 1_000_000_000 + int(nanosec)

    # Frame id string
    frame_len = struct.unpack_from("<I", payload, offset)[0]
    offset += 4 + frame_len
    offset = align(offset, 4)

    # Child frame id string
    child_len = struct.unpack_from("<I", payload, offset)[0]
    offset += 4 + child_len
    offset = align(offset, 4)

    # The message embeds several unused fields (covariances / quality flags)
    # that precede the pose information. Empirically these occupy 36 bytes.
    offset += 36

    position = struct.unpack_from("<ddd", payload, offset)
    offset += 24

    quaternion = struct.unpack_from("<dddd", payload, offset)
    offset += 32

    velocity = struct.unpack_from("<ddd", payload, offset)

    return StateSample(
        timestamp_ns=timestamp_ns,
        position_enu=tuple(float(p) for p in position),
        quaternion_xyzw=tuple(float(q) for q in quaternion),
        velocity_enu=tuple(float(v) for v in velocity),
    )


def load_altitude_samples(conn: sqlite3.Connection,
                          topic_name: str = DEFAULT_ALTITUDE_TOPIC) -> List[AltitudeSample]:
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM topics WHERE name = ?", (topic_name,))
    row = cursor.fetchone()
    if not row:
        print(f"Warning: altitude topic '{topic_name}' not found in bag")
        return []

    topic_id = row[0]
    cursor.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp",
        (topic_id,),
    )

    samples: List[AltitudeSample] = []
    for timestamp_ns, data in cursor.fetchall():
        try:
            distance = decode_distance_sensor(data)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: failed to decode distance_sensor message: {exc}")
            continue

        samples.append(AltitudeSample(timestamp_ns=timestamp_ns,
                                      altitude_agl=float(distance)))
    return samples


def load_state_samples(conn: sqlite3.Connection,
                       topic_name: str = DEFAULT_STATE_TOPIC) -> List[StateSample]:
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM topics WHERE name = ?", (topic_name,))
    row = cursor.fetchone()
    if not row:
        print(f"Warning: state topic '{topic_name}' not found in bag")
        return []

    topic_id = row[0]
    cursor.execute(
        "SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp",
        (topic_id,),
    )

    samples: List[StateSample] = []
    for timestamp_ns, data in cursor.fetchall():
        try:
            state = decode_aspnpvt(data)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: failed to decode aspnpvt message: {exc}")
            continue

        # Prefer the ROS bag timestamp for synchronisation, preserve decoded
        # stamp as additional info in case of drift.
        samples.append(StateSample(
            timestamp_ns=int(timestamp_ns),
            position_enu=state.position_enu,
            quaternion_xyzw=state.quaternion_xyzw,
            velocity_enu=state.velocity_enu,
        ))
    return samples


def quaternion_to_euler(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    """
    Convert quaternion (xyzw) to roll, pitch, yaw (radians).
    """
    # Normalize to guard against accumulating drift
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        return 0.0, 0.0, 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = 1.0 if t2 > 1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch = math.asin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(t3, t4)

    return roll, pitch, yaw


def combine_samples(altitudes: Sequence[AltitudeSample],
                    states: Sequence[StateSample]) -> List[Dict]:
    """
    Merge altitude and state samples by nearest timestamp.
    """
    if not states:
        return []

    alt_iter = iter(altitudes)
    current_alt = next(alt_iter, None)
    next_alt = next(alt_iter, None)
    combined: List[Dict] = []

    for state in states:
        # Advance altitude iterator to bracket current state timestamp
        while next_alt and next_alt.timestamp_ns <= state.timestamp_ns:
            current_alt = next_alt
            next_alt = next(alt_iter, None)

        # Decide which altitude sample is closest in time
        chosen = current_alt
        if current_alt and next_alt:
            if abs(next_alt.timestamp_ns - state.timestamp_ns) < abs(current_alt.timestamp_ns - state.timestamp_ns):
                chosen = next_alt
        elif not current_alt and next_alt:
            chosen = next_alt

        altitude_agl = chosen.altitude_agl if chosen else None
        x, y, z, w = state.quaternion_xyzw
        roll, pitch, yaw = quaternion_to_euler(x, y, z, w)

        combined.append({
            "timestamp_ns": state.timestamp_ns,
            "telemetry": {
                "altitude_agl": altitude_agl,
                "position_enu": {
                    "x": state.position_enu[0],
                    "y": state.position_enu[1],
                    "z": state.position_enu[2],
                },
                "velocity_enu": {
                    "x": state.velocity_enu[0],
                    "y": state.velocity_enu[1],
                    "z": state.velocity_enu[2],
                },
                "quaternion": {
                    "x": x,
                    "y": y,
                    "z": z,
                    "w": w,
                },
                "roll": roll,
                "pitch": pitch,
                "yaw": yaw,
            }
        })

    return combined


def load_frame_timestamps(path: Optional[Path]) -> List[int]:
    """
    Load frame timestamps in nanoseconds from a JSON file.

    Supported formats:
      * Array of integers/floats (interpreted as nanoseconds if >= 1e6,
        otherwise seconds)
      * Dict with `timestamps`, `frame_timestamps`, or `frames` list entries.
      * Dict where each frame entry has `timestamp` / `time_ns` / `time_s` keys.
    """
    if path is None:
        return []

    if not path.exists():
        raise FileNotFoundError(f"Frame timestamp file not found: {path}")

    with path.open("r") as handle:
        raw_payload = handle.read()

    try:
        data = json.loads(raw_payload)
    except json.JSONDecodeError:
        # Fallback for JSON Lines or plain numbers per line
        data_lines: List = []
        for idx, line in enumerate(raw_payload.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data_lines.append(json.loads(stripped))
            except json.JSONDecodeError:
                try:
                    data_lines.append(float(stripped))
                except ValueError as exc:
                    raise ValueError(f"Unable to parse line {idx} in {path}") from exc
        if not data_lines:
            raise ValueError(f"No usable timestamps found in {path}")
        data = data_lines

    def normalize_value(value) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, dict):
            time_keys = (
                "timestamp_ns",
                "time_ns",
                "timestamp",
                "time",
                "last_capture_utc_ns",
                "client_time_ns",
            )
            for key in time_keys:
                if key in value:
                    return int(value[key])
            if "time_s" in value:
                return int(float(value["time_s"]) * 1_000_000_000)
            if "last_capture_utc_s" in value:
                return int(float(value["last_capture_utc_s"]) * 1_000_000_000)
        else:
            val = float(value)
            if val == 0:
                return 0
            if abs(val) >= 1e6:
                return int(val)
            return int(val * 1_000_000_000)
        return None

    candidates: Iterable
    if isinstance(data, list):
        candidates = data
    elif isinstance(data, dict):
        for key in ("timestamps", "frame_timestamps", "frames"):
            if key in data:
                candidates = data[key]
                break
        else:
            raise ValueError(f"Unrecognised timestamp JSON structure: {path}")
    else:
        raise ValueError(f"Unsupported timestamp JSON data type: {type(data)}")

    timestamps: List[int] = []
    for entry in candidates:
        value = normalize_value(entry)
        if value is not None:
            timestamps.append(int(value))

    return timestamps


def synchronise_frames(combined: Sequence[Dict],
                       frame_timestamps_ns: Sequence[int]) -> List[Dict]:
    """Synchronise telemetry entries with frame timestamps."""
    if not combined or not frame_timestamps_ns:
        return []

    telemetry_times = [entry["timestamp_ns"] for entry in combined]
    synchronised: List[Dict] = []

    for frame_id, frame_ts in enumerate(frame_timestamps_ns):
        # Locate closest telemetry sample via numpy for speed on long sequences
        idx = int(np.argmin(np.abs(np.array(telemetry_times, dtype=np.int64) - frame_ts)))
        synchronised.append({
            "frame_id": frame_id,
            "timestamp": frame_ts / 1_000_000_000.0,
            "telemetry": combined[idx]["telemetry"],
        })

    return synchronised


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Extract telemetry from rosbag using KISS ASPN topics")
    parser.add_argument("--bag", required=True,
                        help="Path to rosbag directory or .db3 file")
    parser.add_argument("--output", default="output_kiss/telemetry.json",
                        help="Path to output telemetry JSON (sync file)")
    parser.add_argument("--timestamps",
                        help="Optional JSON file with frame timestamps (ns or s)")
    parser.add_argument("--altitude-topic", default=DEFAULT_ALTITUDE_TOPIC,
                        help="ROS topic name for altitude/distance readings")
    parser.add_argument("--state-topic", default=DEFAULT_STATE_TOPIC,
                        help="ROS topic name for position/attitude readings")

    args = parser.parse_args()

    bag_path = find_db_path(Path(args.bag))
    print(f"Reading rosbag database: {bag_path}")

    conn = sqlite3.connect(bag_path)
    try:
        altitudes = load_altitude_samples(conn, args.altitude_topic)
        states = load_state_samples(conn, args.state_topic)
    finally:
        conn.close()

    print(f"Collected {len(states)} attitude samples and {len(altitudes)} altitude samples")

    combined = combine_samples(altitudes, states)
    if not combined:
        print("No telemetry data extracted; aborting")
        return

    output_path = Path(args.output)
    raw_path = output_path.parent / "telemetry_raw.json"
    save_json(raw_path, combined)
    print(f"Saved raw telemetry to {raw_path}")

    frame_timestamps = load_frame_timestamps(Path(args.timestamps)) if args.timestamps else []
    if frame_timestamps:
        print(f"Synchronising telemetry to {len(frame_timestamps)} frame timestamps")
        synced = synchronise_frames(combined, frame_timestamps)
        save_json(output_path, synced)
        print(f"Saved synchronised telemetry to {output_path}")
    else:
        # Without frame timestamps keep same structure as original pipeline.
        save_json(output_path, combined)
        print(f"No frame timestamps provided; saved combined telemetry to {output_path}")


if __name__ == "__main__":
    main()
