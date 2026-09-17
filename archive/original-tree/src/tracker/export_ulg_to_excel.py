#!/usr/bin/env python3
"""
Exporta dados ULG dos drones para arquivo Excel
"""

from pyulog import ULog
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

def extract_ulg_data(ulg_path, drone_name):
    """
    Extrai dados relevantes do arquivo ULG
    """
    print(f"Processando {drone_name}...")

    ulog = ULog(ulg_path)

    # Extrair vehicle_global_position (GPS)
    global_pos = ulog.get_dataset('vehicle_global_position')

    # Extrair vehicle_local_position
    local_pos = ulog.get_dataset('vehicle_local_position')

    # Extrair vehicle_attitude
    attitude = ulog.get_dataset('vehicle_attitude')

    # Criar DataFrame com GPS data (5 Hz)
    gps_data = pd.DataFrame({
        'timestamp_us': global_pos.data['timestamp'],
        'timestamp_s': global_pos.data['timestamp'] / 1e6,
        'latitude_deg': global_pos.data['lat'],
        'longitude_deg': global_pos.data['lon'],
        'altitude_m': global_pos.data['alt'],
        'alt_ellipsoid_m': global_pos.data['alt_ellipsoid'],
        'eph_m': global_pos.data['eph'],  # Horizontal position error
        'epv_m': global_pos.data['epv'],  # Vertical position error
        'terrain_alt_m': global_pos.data['terrain_alt'],
        'lat_lon_valid': global_pos.data['lat_lon_valid'],
        'alt_valid': global_pos.data['alt_valid'],
        'dead_reckoning': global_pos.data['dead_reckoning']
    })

    # Adicionar coluna com nome do drone
    gps_data['drone'] = drone_name

    # Criar DataFrame com posição local (10 Hz) - amostragem reduzida
    # Pegar apenas a cada 2 amostras para não ficar muito grande
    local_indices = range(0, len(local_pos.data['timestamp']), 2)
    local_data = pd.DataFrame({
        'timestamp_us': local_pos.data['timestamp'][local_indices],
        'timestamp_s': local_pos.data['timestamp'][local_indices] / 1e6,
        'x_m': local_pos.data['x'][local_indices],
        'y_m': local_pos.data['y'][local_indices],
        'z_m': local_pos.data['z'][local_indices],
        'vx_m_s': local_pos.data['vx'][local_indices],
        'vy_m_s': local_pos.data['vy'][local_indices],
        'vz_m_s': local_pos.data['vz'][local_indices],
        'ax_m_s2': local_pos.data['ax'][local_indices],
        'ay_m_s2': local_pos.data['ay'][local_indices],
        'az_m_s2': local_pos.data['az'][local_indices],
        'heading_rad': local_pos.data['heading'][local_indices],
        'heading_deg': np.degrees(local_pos.data['heading'][local_indices]),
        'xy_valid': local_pos.data['xy_valid'][local_indices],
        'z_valid': local_pos.data['z_valid'][local_indices],
        'v_xy_valid': local_pos.data['v_xy_valid'][local_indices],
        'v_z_valid': local_pos.data['v_z_valid'][local_indices]
    })

    # Adicionar coluna com nome do drone
    local_data['drone'] = drone_name

    # Criar DataFrame com attitude/quaternion (20 Hz) - amostragem reduzida
    # Pegar apenas a cada 4 amostras (5 Hz efetivo)
    att_indices = range(0, len(attitude.data['timestamp']), 4)

    # Quaternion components
    q0 = attitude.data['q[0]'][att_indices] if 'q[0]' in attitude.data else np.zeros(len(att_indices))
    q1 = attitude.data['q[1]'][att_indices] if 'q[1]' in attitude.data else np.zeros(len(att_indices))
    q2 = attitude.data['q[2]'][att_indices] if 'q[2]' in attitude.data else np.zeros(len(att_indices))
    q3 = attitude.data['q[3]'][att_indices] if 'q[3]' in attitude.data else np.zeros(len(att_indices))

    # Calcular ângulos de Euler a partir do quaternion
    # Roll (rotação em X)
    roll = np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2))
    # Pitch (rotação em Y)
    pitch = np.arcsin(np.clip(2*(q0*q2 - q3*q1), -1, 1))
    # Yaw (rotação em Z)
    yaw = np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2))

    attitude_data = pd.DataFrame({
        'timestamp_us': attitude.data['timestamp'][att_indices],
        'timestamp_s': attitude.data['timestamp'][att_indices] / 1e6,
        'q_w': q0,
        'q_x': q1,
        'q_y': q2,
        'q_z': q3,
        'roll_rad': roll,
        'pitch_rad': pitch,
        'yaw_rad': yaw,
        'roll_deg': np.degrees(roll),
        'pitch_deg': np.degrees(pitch),
        'yaw_deg': np.degrees(yaw)
    })

    # Adicionar coluna com nome do drone
    attitude_data['drone'] = drone_name

    # Estatísticas resumidas
    stats = {
        'Drone': drone_name,
        'Arquivo': Path(ulg_path).name,
        'Duração (s)': (global_pos.data['timestamp'][-1] - global_pos.data['timestamp'][0]) / 1e6,
        'Amostras GPS': len(global_pos.data['timestamp']),
        'Taxa GPS (Hz)': len(global_pos.data['timestamp']) / ((global_pos.data['timestamp'][-1] - global_pos.data['timestamp'][0]) / 1e6),
        'Primeira Lat': global_pos.data['lat'][0],
        'Primeira Lon': global_pos.data['lon'][0],
        'Última Lat': global_pos.data['lat'][-1],
        'Última Lon': global_pos.data['lon'][-1],
        'Alt Min (m)': global_pos.data['alt'].min(),
        'Alt Max (m)': global_pos.data['alt'].max(),
        'Alt Média (m)': global_pos.data['alt'].mean(),
        'Variação Lat': global_pos.data['lat'].max() - global_pos.data['lat'].min(),
        'Variação Lon': global_pos.data['lon'].max() - global_pos.data['lon'].min(),
        'EPH Médio (m)': global_pos.data['eph'].mean(),
        'EPV Médio (m)': global_pos.data['epv'].mean()
    }

    return gps_data, local_data, attitude_data, stats

def main():
    """
    Exporta dados ULG para Excel
    """
    print("="*60)
    print("EXPORTANDO DADOS ULG PARA EXCEL")
    print("="*60)

    # Caminhos dos arquivos
    blue_ulg = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    white_ulg = "data/multi-view-dataset/data_white_drone/log_42_2025-12-17-15-34-42.ulg"

    # Extrair dados
    blue_gps, blue_local, blue_att, blue_stats = extract_ulg_data(blue_ulg, "blue")
    white_gps, white_local, white_att, white_stats = extract_ulg_data(white_ulg, "white")

    # Combinar dados
    all_gps = pd.concat([blue_gps, white_gps], ignore_index=True)
    all_local = pd.concat([blue_local, white_local], ignore_index=True)
    all_attitude = pd.concat([blue_att, white_att], ignore_index=True)
    all_stats = pd.DataFrame([blue_stats, white_stats])

    # Criar arquivo Excel com múltiplas abas
    output_file = "output/drone_ulg_data.xlsx"

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # Aba de estatísticas resumidas
        all_stats.to_excel(writer, sheet_name='Resumo', index=False)

        # Aba GPS (limitado a primeiras 1000 linhas de cada drone para não ficar muito grande)
        gps_limited = pd.concat([
            blue_gps.head(1000),
            white_gps.head(1000)
        ])
        gps_limited.to_excel(writer, sheet_name='GPS_Data', index=False)

        # Aba de posição local
        local_limited = pd.concat([
            blue_local.head(1000),
            white_local.head(1000)
        ])
        local_limited.to_excel(writer, sheet_name='Local_Position', index=False)

        # Aba de attitude
        att_limited = pd.concat([
            blue_att.head(1000),
            white_att.head(1000)
        ])
        att_limited.to_excel(writer, sheet_name='Attitude', index=False)

        # Adicionar análise comparativa
        comparison = pd.DataFrame({
            'Métrica': [
                'Distância entre drones (m)',
                'Diferença altitude média (m)',
                'Diferença duração voo (s)',
                'Lat centro Blue',
                'Lon centro Blue',
                'Lat centro White',
                'Lon centro White'
            ],
            'Valor': [
                10.6,  # Calculado anteriormente
                blue_stats['Alt Média (m)'] - white_stats['Alt Média (m)'],
                blue_stats['Duração (s)'] - white_stats['Duração (s)'],
                (blue_gps['latitude_deg'].min() + blue_gps['latitude_deg'].max()) / 2,
                (blue_gps['longitude_deg'].min() + blue_gps['longitude_deg'].max()) / 2,
                (white_gps['latitude_deg'].min() + white_gps['latitude_deg'].max()) / 2,
                (white_gps['longitude_deg'].min() + white_gps['longitude_deg'].max()) / 2
            ]
        })
        comparison.to_excel(writer, sheet_name='Comparação', index=False)

    print(f"\n✓ Arquivo Excel criado: {output_file}")
    print("\nAbas disponíveis:")
    print("  1. Resumo - Estatísticas gerais dos voos")
    print("  2. GPS_Data - Dados GPS (primeiras 1000 amostras de cada drone)")
    print("  3. Local_Position - Posição local NED/ENU")
    print("  4. Attitude - Orientação (quaternion e ângulos de Euler)")
    print("  5. Comparação - Análise comparativa entre drones")

    # Também salvar CSVs individuais para análise mais detalhada
    print("\nSalvando CSVs completos...")
    blue_gps.to_csv("output/blue_drone_gps.csv", index=False)
    white_gps.to_csv("output/white_drone_gps.csv", index=False)
    print("  ✓ blue_drone_gps.csv")
    print("  ✓ white_drone_gps.csv")

    print("\nResumo dos dados exportados:")
    print(f"  Blue drone: {len(blue_gps)} amostras GPS")
    print(f"  White drone: {len(white_gps)} amostras GPS")
    print(f"  Total: {len(all_gps)} amostras GPS")

if __name__ == "__main__":
    main()