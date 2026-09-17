#!/usr/bin/env python3
"""
Exporta dados ULG dos drones para arquivos CSV (compatível com Excel)
"""

from pyulog import ULog
import pandas as pd
import numpy as np
from pathlib import Path

def extract_ulg_data(ulg_path, drone_name):
    """
    Extrai dados relevantes do arquivo ULG
    """
    print(f"Processando {drone_name}...")

    ulog = ULog(ulg_path)

    # Extrair vehicle_global_position (GPS)
    global_pos = ulog.get_dataset('vehicle_global_position')

    # Criar DataFrame com GPS data (todos os dados)
    gps_data = pd.DataFrame({
        'drone': drone_name,
        'timestamp_us': global_pos.data['timestamp'],
        'timestamp_s': global_pos.data['timestamp'] / 1e6,
        'latitude_deg': global_pos.data['lat'],
        'longitude_deg': global_pos.data['lon'],
        'altitude_m': global_pos.data['alt'],
        'alt_ellipsoid_m': global_pos.data['alt_ellipsoid'],
        'horizontal_error_m': global_pos.data['eph'],
        'vertical_error_m': global_pos.data['epv'],
        'terrain_alt_m': global_pos.data['terrain_alt'],
        'lat_lon_valid': global_pos.data['lat_lon_valid'],
        'alt_valid': global_pos.data['alt_valid']
    })

    # Extrair vehicle_local_position (amostragem reduzida)
    local_pos = ulog.get_dataset('vehicle_local_position')

    # Reduzir amostragem (pegar a cada 10 amostras = 1 Hz)
    local_indices = range(0, len(local_pos.data['timestamp']), 10)
    local_data = pd.DataFrame({
        'drone': drone_name,
        'timestamp_us': local_pos.data['timestamp'][local_indices],
        'timestamp_s': local_pos.data['timestamp'][local_indices] / 1e6,
        'x_m': local_pos.data['x'][local_indices],
        'y_m': local_pos.data['y'][local_indices],
        'z_m': local_pos.data['z'][local_indices],
        'vx_m_s': local_pos.data['vx'][local_indices],
        'vy_m_s': local_pos.data['vy'][local_indices],
        'vz_m_s': local_pos.data['vz'][local_indices],
        'heading_rad': local_pos.data['heading'][local_indices],
        'heading_deg': np.degrees(local_pos.data['heading'][local_indices])
    })

    # Extrair attitude (quaternion)
    attitude = ulog.get_dataset('vehicle_attitude')

    # Reduzir amostragem (pegar a cada 20 amostras = 1 Hz)
    att_indices = range(0, len(attitude.data['timestamp']), 20)

    # Quaternion components
    q0 = attitude.data['q[0]'][att_indices] if 'q[0]' in attitude.data else np.zeros(len(att_indices))
    q1 = attitude.data['q[1]'][att_indices] if 'q[1]' in attitude.data else np.zeros(len(att_indices))
    q2 = attitude.data['q[2]'][att_indices] if 'q[2]' in attitude.data else np.zeros(len(att_indices))
    q3 = attitude.data['q[3]'][att_indices] if 'q[3]' in attitude.data else np.zeros(len(att_indices))

    # Calcular ângulos de Euler
    roll = np.arctan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2))
    pitch = np.arcsin(np.clip(2*(q0*q2 - q3*q1), -1, 1))
    yaw = np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2))

    attitude_data = pd.DataFrame({
        'drone': drone_name,
        'timestamp_us': attitude.data['timestamp'][att_indices],
        'timestamp_s': attitude.data['timestamp'][att_indices] / 1e6,
        'quaternion_w': q0,
        'quaternion_x': q1,
        'quaternion_y': q2,
        'quaternion_z': q3,
        'roll_deg': np.degrees(roll),
        'pitch_deg': np.degrees(pitch),
        'yaw_deg': np.degrees(yaw)
    })

    # Criar resumo estatístico
    stats = pd.DataFrame({
        'Métrica': [
            'Drone',
            'Arquivo',
            'Duração total (segundos)',
            'Total de amostras GPS',
            'Taxa GPS (Hz)',
            'Primeira latitude',
            'Primeira longitude',
            'Última latitude',
            'Última longitude',
            'Altitude mínima (m)',
            'Altitude máxima (m)',
            'Altitude média (m)',
            'Variação latitude (graus)',
            'Variação longitude (graus)',
            'Variação latitude (metros)',
            'Variação longitude (metros)',
            'Movimento total aprox (m)',
            'Erro horizontal médio (m)',
            'Erro vertical médio (m)'
        ],
        'Valor': [
            drone_name,
            Path(ulg_path).name,
            f"{(global_pos.data['timestamp'][-1] - global_pos.data['timestamp'][0]) / 1e6:.1f}",
            len(global_pos.data['timestamp']),
            f"{len(global_pos.data['timestamp']) / ((global_pos.data['timestamp'][-1] - global_pos.data['timestamp'][0]) / 1e6):.1f}",
            f"{global_pos.data['lat'][0]:.7f}",
            f"{global_pos.data['lon'][0]:.7f}",
            f"{global_pos.data['lat'][-1]:.7f}",
            f"{global_pos.data['lon'][-1]:.7f}",
            f"{global_pos.data['alt'].min():.2f}",
            f"{global_pos.data['alt'].max():.2f}",
            f"{global_pos.data['alt'].mean():.2f}",
            f"{global_pos.data['lat'].max() - global_pos.data['lat'].min():.7f}",
            f"{global_pos.data['lon'].max() - global_pos.data['lon'].min():.7f}",
            f"{(global_pos.data['lat'].max() - global_pos.data['lat'].min()) * 111000:.1f}",
            f"{(global_pos.data['lon'].max() - global_pos.data['lon'].min()) * 111000 * np.cos(np.radians(global_pos.data['lat'][0])):.1f}",
            f"{np.sqrt(((global_pos.data['lat'].max() - global_pos.data['lat'].min()) * 111000)**2 + ((global_pos.data['lon'].max() - global_pos.data['lon'].min()) * 111000 * np.cos(np.radians(global_pos.data['lat'][0])))**2):.1f}",
            f"{global_pos.data['eph'].mean():.2f}",
            f"{global_pos.data['epv'].mean():.2f}"
        ]
    })

    return gps_data, local_data, attitude_data, stats

def main():
    """
    Exporta dados ULG para CSV
    """
    print("="*60)
    print("EXPORTANDO DADOS ULG PARA CSV (EXCEL-COMPATÍVEL)")
    print("="*60)

    # Caminhos dos arquivos
    blue_ulg = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    white_ulg = "data/multi-view-dataset/data_white_drone/log_42_2025-12-17-15-34-42.ulg"

    # Criar diretório de output se não existir
    Path("output").mkdir(exist_ok=True)

    # Extrair dados
    blue_gps, blue_local, blue_att, blue_stats = extract_ulg_data(blue_ulg, "blue")
    white_gps, white_local, white_att, white_stats = extract_ulg_data(white_ulg, "white")

    # Salvar arquivos CSV separados
    print("\nSalvando arquivos CSV...")

    # 1. GPS completo de cada drone
    blue_gps.to_csv("output/blue_drone_gps_complete.csv", index=False)
    white_gps.to_csv("output/white_drone_gps_complete.csv", index=False)
    print("  ✓ blue_drone_gps_complete.csv ({} linhas)".format(len(blue_gps)))
    print("  ✓ white_drone_gps_complete.csv ({} linhas)".format(len(white_gps)))

    # 2. GPS combinado (primeiras 2000 linhas de cada para não ficar muito grande)
    combined_gps = pd.concat([
        blue_gps.head(2000),
        white_gps.head(2000)
    ])
    combined_gps.to_csv("output/both_drones_gps_sample.csv", index=False)
    print("  ✓ both_drones_gps_sample.csv ({} linhas)".format(len(combined_gps)))

    # 3. Posição local
    combined_local = pd.concat([blue_local, white_local])
    combined_local.to_csv("output/both_drones_local_position.csv", index=False)
    print("  ✓ both_drones_local_position.csv ({} linhas)".format(len(combined_local)))

    # 4. Attitude/Orientação
    combined_att = pd.concat([blue_att, white_att])
    combined_att.to_csv("output/both_drones_attitude.csv", index=False)
    print("  ✓ both_drones_attitude.csv ({} linhas)".format(len(combined_att)))

    # 5. Estatísticas resumidas
    combined_stats = pd.concat([
        blue_stats.assign(Drone='Blue'),
        white_stats.assign(Drone='White')
    ])
    combined_stats.to_csv("output/drones_statistics_summary.csv", index=False)
    print("  ✓ drones_statistics_summary.csv")

    # 6. Criar arquivo de comparação
    print("\nCriando arquivo de comparação...")

    # Calcular distância entre drones
    blue_lat_mean = blue_gps['latitude_deg'].mean()
    blue_lon_mean = blue_gps['longitude_deg'].mean()
    white_lat_mean = white_gps['latitude_deg'].mean()
    white_lon_mean = white_gps['longitude_deg'].mean()

    R = 6371000  # metros
    lat1, lon1 = np.radians(blue_lat_mean), np.radians(blue_lon_mean)
    lat2, lon2 = np.radians(white_lat_mean), np.radians(white_lon_mean)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    distance = R * c

    comparison = pd.DataFrame({
        'Análise Comparativa': [
            'Distância média entre drones (m)',
            'Blue - Latitude média',
            'Blue - Longitude média',
            'Blue - Altitude média (m)',
            'White - Latitude média',
            'White - Longitude média',
            'White - Altitude média (m)',
            'Diferença altitude média (m)',
            'Blue - Duração voo (min)',
            'White - Duração voo (min)',
            'Blue - Total amostras GPS',
            'White - Total amostras GPS'
        ],
        'Valor': [
            f"{distance:.1f}",
            f"{blue_lat_mean:.7f}",
            f"{blue_lon_mean:.7f}",
            f"{blue_gps['altitude_m'].mean():.2f}",
            f"{white_lat_mean:.7f}",
            f"{white_lon_mean:.7f}",
            f"{white_gps['altitude_m'].mean():.2f}",
            f"{blue_gps['altitude_m'].mean() - white_gps['altitude_m'].mean():.2f}",
            f"{(blue_gps['timestamp_s'].max() - blue_gps['timestamp_s'].min()) / 60:.1f}",
            f"{(white_gps['timestamp_s'].max() - white_gps['timestamp_s'].min()) / 60:.1f}",
            len(blue_gps),
            len(white_gps)
        ]
    })
    comparison.to_csv("output/drones_comparison.csv", index=False)
    print("  ✓ drones_comparison.csv")

    print("\n" + "="*60)
    print("RESUMO DOS ARQUIVOS CRIADOS")
    print("="*60)
    print("\n📁 Arquivos GPS completos:")
    print("   • blue_drone_gps_complete.csv - Todos dados GPS do drone azul")
    print("   • white_drone_gps_complete.csv - Todos dados GPS do drone branco")
    print("\n📁 Arquivos de amostra:")
    print("   • both_drones_gps_sample.csv - Amostra de GPS dos dois drones")
    print("   • both_drones_local_position.csv - Posições locais (x,y,z)")
    print("   • both_drones_attitude.csv - Orientação (quaternion e ângulos)")
    print("\n📁 Arquivos de análise:")
    print("   • drones_statistics_summary.csv - Estatísticas resumidas")
    print("   • drones_comparison.csv - Comparação entre drones")
    print("\n✅ Todos os arquivos podem ser abertos no Excel!")

if __name__ == "__main__":
    main()