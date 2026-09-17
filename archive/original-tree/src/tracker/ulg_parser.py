#!/usr/bin/env python3
"""
ULG Parser Module
Extracts drone pose data (position and quaternion) from PX4 ULG log files
Compatible interface with existing rosbag parser functions
"""

import numpy as np
from pyulog import ULog
from pyulog.px4 import PX4ULog


def ned_to_enu(position_ned, quaternion_ned):
    """
    Convert position and quaternion from NED to ENU coordinate system

    NED: North-East-Down (PX4 standard)
    ENU: East-North-Up (ROS standard)

    Args:
        position_ned: [x_north, y_east, z_down]
        quaternion_ned: [w, x, y, z] in NED frame

    Returns:
        position_enu: [x_east, y_north, z_up]
        quaternion_enu: [w, x, y, z] in ENU frame
    """
    # Position conversion: NED to ENU
    # ENU_x = NED_y (East = East)
    # ENU_y = NED_x (North = North)
    # ENU_z = -NED_z (Up = -Down)
    position_enu = np.array([
        position_ned[1],  # x_east = y_east
        position_ned[0],  # y_north = x_north
        -position_ned[2]  # z_up = -z_down
    ])

    # Quaternion conversion: rotate 90 degrees about z-axis, then 180 about x-axis
    # This is equivalent to the rotation matrix:
    # R_NED_to_ENU = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]

    # For quaternions, we need to apply the transformation
    # q_ENU = q_transform * q_NED
    # where q_transform represents the coordinate transformation

    w, x, y, z = quaternion_ned

    # Apply coordinate system rotation
    # This is the quaternion equivalent of the rotation matrix above
    quaternion_enu = np.array([w, y, x, -z])

    # Normalize to ensure unit quaternion
    quaternion_enu = quaternion_enu / np.linalg.norm(quaternion_enu)

    return position_enu, quaternion_enu


def load_ulg_poses(ulg_path, use_enu=True, verbose=True):
    """
    Load drone poses from PX4 ULG file

    Args:
        ulg_path: Path to the .ulg file
        use_enu: If True, convert from NED to ENU coordinate system (default: True)
        verbose: Print loading information (default: True)

    Returns:
        timestamps: numpy array of timestamps in nanoseconds
        positions: numpy array of positions (N, 3) in ENU or NED
        quaternions: numpy array of quaternions (N, 4) [w, x, y, z] in ENU or NED
    """

    if verbose:
        print(f"Loading ULG file: {ulg_path}")

    try:
        # Load the ULG file
        ulog = ULog(ulg_path)
        px4 = PX4ULog(ulog)

        # Try to get vehicle_local_position (most accurate for local tracking)
        # This contains position in NED frame relative to home position
        if 'vehicle_local_position' in [d.name for d in ulog.data_list]:
            local_pos_data = ulog.get_dataset('vehicle_local_position')

            # Extract timestamps (in microseconds from ULG, convert to nanoseconds)
            timestamps = local_pos_data.data['timestamp'] * 1000  # Convert µs to ns

            # Extract positions (NED frame)
            x = local_pos_data.data['x']
            y = local_pos_data.data['y']
            z = local_pos_data.data['z']
            positions_ned = np.column_stack((x, y, z))

            if verbose:
                print(f"Found vehicle_local_position topic with {len(timestamps)} samples")

        else:
            raise ValueError("vehicle_local_position topic not found in ULG file")

        # Try to get vehicle_attitude for orientation
        if 'vehicle_attitude' in [d.name for d in ulog.data_list]:
            attitude_data = ulog.get_dataset('vehicle_attitude')

            # Get quaternion data [w, x, y, z]
            q_w = attitude_data.data['q[0]']
            q_x = attitude_data.data['q[1]']
            q_y = attitude_data.data['q[2]']
            q_z = attitude_data.data['q[3]']
            quaternions_ned = np.column_stack((q_w, q_x, q_y, q_z))

            # Get attitude timestamps
            attitude_timestamps = attitude_data.data['timestamp'] * 1000  # Convert µs to ns

            # Interpolate quaternions to match position timestamps if needed
            if len(attitude_timestamps) != len(timestamps):
                if verbose:
                    print(f"Interpolating attitude data ({len(attitude_timestamps)} samples) to match position timestamps")

                # Simple nearest-neighbor interpolation for quaternions
                # (proper SLERP can be added if needed)
                interpolated_quats = np.zeros((len(timestamps), 4))
                for i, ts in enumerate(timestamps):
                    nearest_idx = np.argmin(np.abs(attitude_timestamps - ts))
                    interpolated_quats[i] = quaternions_ned[nearest_idx]
                quaternions_ned = interpolated_quats
        else:
            # If no attitude data, use identity quaternion
            if verbose:
                print("Warning: No attitude data found, using identity quaternion")
            quaternions_ned = np.tile([1, 0, 0, 0], (len(timestamps), 1))

        # Convert to ENU if requested
        if use_enu:
            if verbose:
                print("Converting from NED to ENU coordinate system")

            positions_enu = np.zeros_like(positions_ned)
            quaternions_enu = np.zeros_like(quaternions_ned)

            for i in range(len(timestamps)):
                positions_enu[i], quaternions_enu[i] = ned_to_enu(
                    positions_ned[i], quaternions_ned[i]
                )

            positions = positions_enu
            quaternions = quaternions_enu
            coord_system = "ENU"
        else:
            positions = positions_ned
            quaternions = quaternions_ned
            coord_system = "NED"

        if verbose:
            print(f"\nSuccessfully loaded {len(timestamps)} poses from ULG")
            print(f"Coordinate system: {coord_system}")
            print(f"Time range: {(timestamps[-1] - timestamps[0]) / 1e9:.2f} seconds")
            print(f"First position: [{positions[0, 0]:.3f}, {positions[0, 1]:.3f}, {positions[0, 2]:.3f}]")
            print(f"Last position: [{positions[-1, 0]:.3f}, {positions[-1, 1]:.3f}, {positions[-1, 2]:.3f}]")

            # Check quaternion normalization
            first_quat_norm = np.linalg.norm(quaternions[0])
            print(f"First quaternion: [{quaternions[0, 0]:.3f}, {quaternions[0, 1]:.3f}, "
                  f"{quaternions[0, 2]:.3f}, {quaternions[0, 3]:.3f}] (norm: {first_quat_norm:.4f})")

        return timestamps, positions, quaternions

    except Exception as e:
        print(f"Error loading ULG file: {e}")
        import traceback
        traceback.print_exc()
        return np.array([]), np.array([]), np.array([])


def get_ulg_info(ulg_path):
    """
    Print information about available topics in a ULG file

    Args:
        ulg_path: Path to the .ulg file
    """
    try:
        ulog = ULog(ulg_path)

        print(f"\nULG File Information: {ulg_path}")
        print("-" * 50)

        # Print general info
        msg_info = ulog.msg_info_dict
        print(f"System: {msg_info.get('sys_name', 'Unknown')}")
        print(f"Hardware: {msg_info.get('hw_name', 'Unknown')}")
        print(f"Software Version: {msg_info.get('sw_version', 'Unknown')}")

        # Print available topics
        print(f"\nAvailable topics ({len(ulog.data_list)}):")
        topics = sorted(set([d.name for d in ulog.data_list]))
        for topic in topics:
            datasets = [d for d in ulog.data_list if d.name == topic]
            print(f"  - {topic} ({len(datasets)} instance(s))")

        # Print parameters
        print(f"\nParameters: {len(ulog.initial_parameters)} initial parameters")

        # Print time range
        first_timestamp = None
        last_timestamp = None
        for d in ulog.data_list:
            if len(d.data['timestamp']) > 0:
                if first_timestamp is None or d.data['timestamp'][0] < first_timestamp:
                    first_timestamp = d.data['timestamp'][0]
                if last_timestamp is None or d.data['timestamp'][-1] > last_timestamp:
                    last_timestamp = d.data['timestamp'][-1]

        if first_timestamp and last_timestamp:
            duration = (last_timestamp - first_timestamp) / 1e6  # Convert to seconds
            print(f"\nRecording duration: {duration:.2f} seconds")

    except Exception as e:
        print(f"Error reading ULG file: {e}")


if __name__ == "__main__":
    # Test with the blue drone ULG file
    test_ulg_path = "/home/ericyos/tub/ubaswarm_ws/src/tracker/data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"

    print("Testing ULG parser with blue drone data...")
    print("=" * 60)

    # Get file info
    get_ulg_info(test_ulg_path)

    print("\n" + "=" * 60)
    print("Loading poses...")
    print("=" * 60)

    # Load poses
    timestamps, positions, quaternions = load_ulg_poses(test_ulg_path, use_enu=True, verbose=True)

    if len(timestamps) > 0:
        print(f"\nTest successful! Loaded {len(timestamps)} poses.")
    else:
        print("\nTest failed: No poses loaded.")