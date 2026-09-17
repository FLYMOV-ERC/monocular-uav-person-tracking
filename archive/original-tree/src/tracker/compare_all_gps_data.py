#!/usr/bin/env python3
"""
Compara dados GPS de ambos os drones e da pessoa para investigar discrepâncias
"""

from pyulog import ULog
import numpy as np
import pandas as pd
from pathlib import Path

def get_drone_gps(ulg_path, drone_name):
    """
    Extrai posição GPS de um arquivo ULG
    """
    print(f"\n{'='*60}")
    print(f"DRONE {drone_name.upper()}")
    print('='*60)

    print(f"Arquivo: {Path(ulg_path).name}")

    try:
        ulog = ULog(ulg_path)

        # Tentar vehicle_global_position
        if 'vehicle_global_position' in [d.name for d in ulog.data_list]:
            global_pos = ulog.get_dataset('vehicle_global_position')

            # Pegar valores de GPS
            lat_values = global_pos.data['lat']
            lon_values = global_pos.data['lon']
            alt_values = global_pos.data['alt']
            timestamps = global_pos.data['timestamp']

            # CORREÇÃO: Os valores já estão em GRAUS, não radianos!
            # (Foi um erro de interpretação anterior)

            # Encontrar primeira posição válida
            valid_idx = np.where(~np.isnan(lat_values))[0]

            if len(valid_idx) > 0:
                first_idx = valid_idx[0]
                last_idx = valid_idx[-1]

                first_lat = lat_values[first_idx]
                first_lon = lon_values[first_idx]
                first_alt = alt_values[first_idx]

                last_lat = lat_values[last_idx]
                last_lon = lon_values[last_idx]
                last_alt = alt_values[last_idx]

                print(f"\nPrimeira posição GPS:")
                print(f"  Latitude:  {first_lat:.7f}°")
                print(f"  Longitude: {first_lon:.7f}°")
                print(f"  Altitude:  {first_alt:.2f} m")
                print(f"  Timestamp: {timestamps[first_idx]/1e6:.2f} s")

                print(f"\nÚltima posição GPS:")
                print(f"  Latitude:  {last_lat:.7f}°")
                print(f"  Longitude: {last_lon:.7f}°")
                print(f"  Altitude:  {last_alt:.2f} m")
                print(f"  Timestamp: {timestamps[last_idx]/1e6:.2f} s")

                # Estatísticas
                lat_range = lat_values[valid_idx].max() - lat_values[valid_idx].min()
                lon_range = lon_values[valid_idx].max() - lon_values[valid_idx].min()

                print(f"\nEstatísticas do voo:")
                print(f"  Duração: {(timestamps[last_idx] - timestamps[first_idx])/1e6:.1f} segundos")
                print(f"  Variação Latitude:  {lat_range:.7f}° ({lat_range * 111000:.1f} m)")
                print(f"  Variação Longitude: {lon_range:.7f}° ({lon_range * 111000 * np.cos(np.radians(first_lat)):.1f} m)")
                print(f"  Variação Altitude:  {alt_values[valid_idx].max() - alt_values[valid_idx].min():.1f} m")

                # Verificar se o drone se moveu significativamente
                total_movement = np.sqrt((lat_range * 111000)**2 + (lon_range * 111000 * np.cos(np.radians(first_lat)))**2)
                print(f"  Movimento total: ~{total_movement:.1f} m")

                return {
                    'name': drone_name,
                    'first_lat': first_lat,
                    'first_lon': first_lon,
                    'last_lat': last_lat,
                    'last_lon': last_lon,
                    'lat_range': lat_range,
                    'lon_range': lon_range,
                    'movement': total_movement
                }

        else:
            print("✗ Sem dados de vehicle_global_position")

    except Exception as e:
        print(f"✗ Erro ao processar arquivo: {e}")

    return None

def get_person_gps(person_name):
    """
    Obtém dados GPS da pessoa
    """
    print(f"\n{'='*60}")
    print(f"PESSOA: {person_name.upper()}")
    print('='*60)

    csv_path = f"data/multi-view-dataset/gps_recordings_persons/Track_{person_name}/Location.csv"

    if not Path(csv_path).exists():
        print(f"✗ Arquivo não encontrado: {csv_path}")
        return None

    # Ler CSV
    df = pd.read_csv(csv_path)
    df.columns = [col.strip('"').replace(' ', '_').replace('(', '').replace(')', '') for col in df.columns]

    # Filtrar valores válidos
    valid_df = df[~df['Latitude_°'].isna()]

    if len(valid_df) == 0:
        print(f"✗ Sem dados GPS válidos para {person_name}")
        return None

    first_lat = valid_df.iloc[0]['Latitude_°']
    first_lon = valid_df.iloc[0]['Longitude_°']
    last_lat = valid_df.iloc[-1]['Latitude_°']
    last_lon = valid_df.iloc[-1]['Longitude_°']

    print(f"Arquivo: {Path(csv_path).name}")
    print(f"Total de pontos: {len(valid_df)}")

    print(f"\nPrimeira posição GPS:")
    print(f"  Latitude:  {first_lat:.7f}°")
    print(f"  Longitude: {first_lon:.7f}°")
    print(f"  Tempo: {valid_df.iloc[0]['Time_s']:.2f} s")

    print(f"\nÚltima posição GPS:")
    print(f"  Latitude:  {last_lat:.7f}°")
    print(f"  Longitude: {last_lon:.7f}°")
    print(f"  Tempo: {valid_df.iloc[-1]['Time_s']:.2f} s")

    # Estatísticas
    lat_range = valid_df['Latitude_°'].max() - valid_df['Latitude_°'].min()
    lon_range = valid_df['Longitude_°'].max() - valid_df['Longitude_°'].min()

    print(f"\nEstatísticas do trajeto:")
    print(f"  Duração: {valid_df['Time_s'].max() - valid_df['Time_s'].min():.1f} segundos")
    print(f"  Variação Latitude:  {lat_range:.7f}° ({lat_range * 111000:.1f} m)")
    print(f"  Variação Longitude: {lon_range:.7f}° ({lon_range * 111000 * np.cos(np.radians(first_lat)):.1f} m)")

    total_movement = np.sqrt((lat_range * 111000)**2 + (lon_range * 111000 * np.cos(np.radians(first_lat)))**2)
    print(f"  Movimento total: ~{total_movement:.1f} m")

    # Velocidade média se disponível
    if 'Velocity_m/s' in valid_df.columns:
        avg_velocity = valid_df['Velocity_m/s'].mean()
        print(f"  Velocidade média: {avg_velocity:.2f} m/s")

    # Precisão GPS
    if 'Horizontal_Accuracy_m' in valid_df.columns:
        avg_accuracy = valid_df['Horizontal_Accuracy_m'].mean()
        print(f"  Precisão média: {avg_accuracy:.2f} m")

    return {
        'name': person_name,
        'first_lat': first_lat,
        'first_lon': first_lon,
        'last_lat': last_lat,
        'last_lon': last_lon,
        'lat_range': lat_range,
        'lon_range': lon_range,
        'movement': total_movement
    }

def calculate_distance(lat1, lon1, lat2, lon2):
    """
    Calcula distância entre dois pontos GPS usando Haversine
    """
    R = 6371000  # metros
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def main():
    """
    Compara todos os dados GPS disponíveis
    """
    print("="*70)
    print("ANÁLISE COMPARATIVA DE TODOS OS DADOS GPS")
    print("="*70)

    results = []

    # Drone Blue
    blue_ulg = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    blue_data = get_drone_gps(blue_ulg, "blue")
    if blue_data:
        results.append(blue_data)

    # Drone White
    white_ulg = "data/multi-view-dataset/data_white_drone/log_42_2025-12-17-15-34-42.ulg"
    white_data = get_drone_gps(white_ulg, "white")
    if white_data:
        results.append(white_data)

    # Pessoa Leon
    leon_data = get_person_gps("leon")
    if leon_data:
        results.append(leon_data)

    # Pessoa Mats (se existir)
    mats_data = get_person_gps("mats")
    if mats_data:
        results.append(mats_data)

    # Comparação de distâncias
    if len(results) >= 2:
        print("\n" + "="*70)
        print("MATRIZ DE DISTÂNCIAS ENTRE LOCALIZAÇÕES")
        print("="*70)

        print("\nDistâncias entre as primeiras posições GPS (em metros):\n")

        # Cabeçalho
        print(f"{'':12}", end='')
        for r in results:
            print(f"{r['name']:12}", end='')
        print()

        # Matriz de distâncias
        for i, r1 in enumerate(results):
            print(f"{r1['name']:12}", end='')
            for j, r2 in enumerate(results):
                if i == j:
                    print(f"{'---':>12}", end='')
                else:
                    dist = calculate_distance(
                        r1['first_lat'], r1['first_lon'],
                        r2['first_lat'], r2['first_lon']
                    )
                    print(f"{dist:12.1f}", end='')
            print()

        # Análise
        print("\n" + "="*70)
        print("ANÁLISE E HIPÓTESES")
        print("="*70)

        if blue_data and white_data:
            dist_drones = calculate_distance(
                blue_data['first_lat'], blue_data['first_lon'],
                white_data['first_lat'], white_data['first_lon']
            )

            print(f"\n1. Distância entre os dois drones: {dist_drones:.1f} m")

            if dist_drones < 100:
                print("   ✓ Drones estavam próximos (mesma sessão de voo)")
            else:
                print("   ✗ Drones estavam distantes (sessões diferentes?)")

        if (blue_data or white_data) and leon_data:
            drone_data = blue_data or white_data
            dist_to_leon = calculate_distance(
                drone_data['first_lat'], drone_data['first_lon'],
                leon_data['first_lat'], leon_data['first_lon']
            )

            print(f"\n2. Distância do drone para Leon: {dist_to_leon:.1f} m")

            if dist_to_leon > 1000:
                print("   ✗ PROBLEMA: GPS e drone estão em locais muito diferentes!")
                print("   Possíveis explicações:")
                print("   a) Dados de sessões/dias diferentes")
                print("   b) GPS foi gravado em outro local")
                print("   c) Erro na sincronização de dados")
            elif dist_to_leon > 100:
                print("   ⚠ Distância suspeita - pode haver problema de sincronização")
            else:
                print("   ✓ Distância razoável para tracking")

        # Verificar timestamps e datas
        print("\n3. Análise temporal:")
        print("   Drone Blue:  log_35_2025-12-17-15-40-50.ulg (17 Dez 2025, 15:40)")
        print("   Drone White: log_42_2025-12-17-15-34-42.ulg (17 Dez 2025, 15:34)")
        print("   GPS Leon/Mats: Verificar metadados de tempo no arquivo")

        # Conclusão
        print("\n" + "="*70)
        print("CONCLUSÃO")
        print("="*70)

        if (blue_data or white_data) and leon_data:
            dist_to_leon = calculate_distance(
                (blue_data or white_data)['first_lat'],
                (blue_data or white_data)['first_lon'],
                leon_data['first_lat'],
                leon_data['first_lon']
            )

            if dist_to_leon > 1000:
                print("\n⚠️ DADOS INCOMPATÍVEIS!")
                print(f"Os dados GPS da pessoa estão a {dist_to_leon:.0f} metros dos drones.")
                print("Isso indica que os dados são de SESSÕES ou LOCAIS DIFERENTES.")
                print("\nPara validação com GPS, é necessário:")
                print("1. GPS gravado NO MESMO LOCAL que o voo dos drones")
                print("2. GPS gravado NO MESMO MOMENTO do voo")
                print("3. Sincronização temporal correta entre todos os dispositivos")

if __name__ == "__main__":
    main()