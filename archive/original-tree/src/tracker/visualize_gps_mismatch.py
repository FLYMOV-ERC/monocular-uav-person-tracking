#!/usr/bin/env python3
"""
Visualize GPS Data Mismatch
Shows that GPS and drone data are from different locations
"""

import numpy as np
import matplotlib.pyplot as plt
from pyulog import ULog
import pandas as pd
from pathlib import Path

def visualize_gps_mismatch():
    """
    Create visualization showing GPS and drone are at different locations
    """

    # Load drone GPS position
    ulg_path = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    ulog = ULog(ulg_path)

    drone_lat, drone_lon = None, None
    if 'vehicle_global_position' in [d.name for d in ulog.data_list]:
        global_pos = ulog.get_dataset('vehicle_global_position')
        valid_idx = np.where(~np.isnan(global_pos.data['lat']))[0]
        if len(valid_idx) > 0:
            drone_lat = global_pos.data['lat'][valid_idx[0]]
            drone_lon = global_pos.data['lon'][valid_idx[0]]

    # Load person GPS track
    gps_path = Path("data/multi-view-dataset/gps_recordings_persons/Track_leon/Location.csv")
    gps_df = pd.read_csv(gps_path)
    gps_df.columns = [col.strip('"').replace(' ', '_').replace('(', '').replace(')', '') for col in gps_df.columns]

    # Get GPS positions
    valid_gps = gps_df[~gps_df['Latitude_°'].isna()]
    person_lats = valid_gps['Latitude_°'].values
    person_lons = valid_gps['Longitude_°'].values

    # Create figure with map view
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    # Plot 1: Geographic view showing both locations
    ax1.scatter(drone_lon, drone_lat, c='blue', s=200, marker='*', label='Drone Location', zorder=5)
    ax1.plot(person_lons, person_lats, 'r-', alpha=0.5, label='Leon GPS Track', linewidth=2)
    ax1.scatter(person_lons[0], person_lats[0], c='red', s=100, marker='o', label='Leon Start', zorder=4)

    # Add labels
    ax1.text(drone_lon, drone_lat + 0.0005, 'Drone\n(52.6217°, 13.1535°)',
             ha='center', va='bottom', fontsize=10, color='blue')
    ax1.text(person_lons[0], person_lats[0] - 0.0005, 'Leon GPS\n(52.6167°, 13.1295°)',
             ha='center', va='top', fontsize=10, color='red')

    ax1.set_xlabel('Longitude (°)')
    ax1.set_ylabel('Latitude (°)')
    ax1.set_title('GPS Locations - Different Recording Sessions')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Calculate distance
    R = 6371000  # Earth radius in meters
    lat1, lon1 = np.radians(drone_lat), np.radians(drone_lon)
    lat2, lon2 = np.radians(person_lats[0]), np.radians(person_lons[0])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    distance = R * c

    # Plot 2: Local coordinate view (if using first GPS as origin)
    # Convert to local meters using first GPS point as origin
    lat_to_meters = R * np.pi / 180.0
    lon_to_meters = lat_to_meters * np.cos(np.radians(person_lats[0]))

    # Leon's track in local coords (relative to his start)
    leon_x = (person_lons - person_lons[0]) * lon_to_meters
    leon_y = (person_lats - person_lats[0]) * lat_to_meters

    # Drone position relative to Leon's start
    drone_x = (drone_lon - person_lons[0]) * lon_to_meters
    drone_y = (drone_lat - person_lats[0]) * lat_to_meters

    ax2.plot(leon_x, leon_y, 'r-', alpha=0.5, label='Leon Track', linewidth=2)
    ax2.scatter(0, 0, c='red', s=100, marker='o', label='Origin (Leon start)', zorder=4)
    ax2.scatter(drone_x, drone_y, c='blue', s=200, marker='*', label=f'Drone ({distance:.0f}m away)', zorder=5)

    # Draw distance line
    ax2.plot([0, drone_x], [0, drone_y], 'k--', alpha=0.3, label=f'Distance: {distance:.0f}m')

    # Add circle to show scale
    circle = plt.Circle((0, 0), 100, fill=False, edgecolor='gray', linestyle=':', alpha=0.5)
    ax2.add_patch(circle)
    ax2.text(0, 100, '100m', ha='center', va='bottom', fontsize=8, color='gray')

    ax2.set_xlabel('East (meters)')
    ax2.set_ylabel('North (meters)')
    ax2.set_title('Local Coordinates - Shows 1.7km Separation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.axis('equal')

    # Add main title
    fig.suptitle('GPS Data Mismatch - Recording Sessions at Different Locations',
                 fontsize=14, fontweight='bold')

    # Add info text
    info_text = (
        f"Data Analysis Results:\n"
        f"• Drone GPS: {drone_lat:.6f}°, {drone_lon:.6f}° (Blue drone, Dec 17, 15:40)\n"
        f"• Leon GPS: {person_lats[0]:.6f}°, {person_lons[0]:.6f}° (Smartphone recording)\n"
        f"• Distance between locations: {distance:.0f} meters (1.7 km)\n"
        f"• Conclusion: GPS and drone data are from different recording sessions/locations"
    )

    fig.text(0.5, 0.02, info_text, ha='center', va='top', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.8))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)

    # Save figure
    output_path = "output/gps_mismatch_visualization.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")

    plt.show()

    return distance

if __name__ == "__main__":
    distance = visualize_gps_mismatch()
    print(f"\n" + "="*60)
    print("GPS DATA MISMATCH ANALYSIS")
    print("="*60)
    print(f"Distance between drone and GPS recording: {distance:.0f} meters")
    print("\nThe GPS data (Leon's smartphone) and drone video are from")
    print("different recording sessions at locations 1.7km apart.")
    print("\nThis explains why GPS projection shows impossible distances.")
    print("To properly validate tracking with GPS, we need GPS data")
    print("recorded at the same location and time as the drone flight.")