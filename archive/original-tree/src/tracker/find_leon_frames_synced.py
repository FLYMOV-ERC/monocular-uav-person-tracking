#!/usr/bin/env python3
"""
Encontra frames onde Leon estava próximo usando sincronização correta
"""

import pandas as pd
import numpy as np
import json

def find_leon_closest_frames():
    """
    Encontra frames onde Leon estava mais próximo usando sincronização visual
    """

    print("="*70)
    print("BUSCA POR FRAMES COM LEON PRÓXIMO (SINCRONIZADO)")
    print("="*70)

    # Carregar GPS do Leon
    gps_df = pd.read_csv('data/multi-view-dataset/gps_recordings_persons/Track_leon/Location.csv')
    gps_df.columns = [col.strip('"').replace(' ', '_').replace('(', '').replace(')', '') for col in gps_df.columns]

    # GPS start time
    time_df = pd.read_csv('data/multi-view-dataset/gps_recordings_persons/Track_leon/meta/time.csv')
    time_df.columns = [col.strip('"').replace(' ', '_') for col in time_df.columns]
    gps_start_utc = time_df[time_df['event'] == 'START'].iloc[0]['system_time']

    print(f"\n1. GPS do Leon:")
    print(f"   Início: {pd.Timestamp(gps_start_utc, unit='s')}")
    print(f"   Duração: {gps_df['Time_s'].max():.1f} segundos")

    # Calcular distância ao drone
    drone_lat = 52.6216790
    drone_lon = 13.1535293

    R = 6371000
    lat_to_m = R * np.pi / 180.0
    lon_to_m = lat_to_m * np.cos(np.radians(drone_lat))

    gps_df['x_local'] = (gps_df['Longitude_°'] - drone_lon) * lon_to_m
    gps_df['y_local'] = (gps_df['Latitude_°'] - drone_lat) * lat_to_m
    gps_df['distance'] = np.sqrt(gps_df['x_local']**2 + gps_df['y_local']**2)

    # Calcular timestamp absoluto GPS
    gps_df['timestamp_abs'] = gps_start_utc + gps_df['Time_s']

    # Carregar timestamps do vídeo
    metadata_path = "data/multi-view-dataset/data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
    frame_timestamps_ns = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                frame_timestamps_ns.append(data['server_capture_utc_ns'])

    frame_timestamps_ns = np.array(frame_timestamps_ns)
    frame_timestamps_s = frame_timestamps_ns / 1e9

    print(f"\n2. Vídeo:")
    print(f"   Início: {pd.Timestamp(frame_timestamps_ns[0], unit='ns')}")
    print(f"   Total de frames: {len(frame_timestamps_ns)}")

    # SINCRONIZAÇÃO VISUAL: Frame 290 = decolagem
    # No ULG: decolagem em t=75.886s
    # Offset calculado: 1765981685.322210 segundos

    # Mas vamos usar uma abordagem mais simples:
    # Frame 290 corresponde ao momento de decolagem
    # Vamos mapear GPS timestamps para frames

    print(f"\n3. Mapeamento GPS → Frames:")

    # Para cada ponto GPS, encontrar frame correspondente
    gps_frames = []
    for idx, row in gps_df.iterrows():
        gps_time_ns = row['timestamp_abs'] * 1e9

        # Encontrar frame mais próximo
        frame_idx = np.argmin(np.abs(frame_timestamps_ns - gps_time_ns))

        # Verificar se está dentro de uma tolerância razoável (0.1s)
        time_diff = abs(frame_timestamps_ns[frame_idx] - gps_time_ns) / 1e9

        if time_diff < 0.1:  # 100ms de tolerância
            gps_frames.append(frame_idx)
        else:
            gps_frames.append(-1)  # Marca como inválido

    gps_df['frame'] = gps_frames

    # Filtrar apenas GPS com frames válidos
    gps_valid = gps_df[gps_df['frame'] >= 0].copy()

    print(f"   GPS pontos com frames válidos: {len(gps_valid)}")

    if len(gps_valid) > 0:
        # Encontrar mais próximos
        closest = gps_valid.nsmallest(20, 'distance')

        print(f"\n4. FRAMES ONDE LEON ESTAVA MAIS PRÓXIMO:")
        print("="*60)

        frames_to_test = []
        for idx, row in closest.head(10).iterrows():
            frame = row['frame']
            dist = row['distance']
            x = row['x_local']
            y = row['y_local']

            print(f"\nFrame {frame}:")
            print(f"  GPS time: {row['Time_s']:.1f}s")
            print(f"  Distância: {dist:.1f}m")
            print(f"  Posição local: ({x:.1f}, {y:.1f})m")
            print(f"  GPS: {row['Latitude_°']:.6f}, {row['Longitude_°']:.6f}")

            if frame not in frames_to_test and 0 <= frame < len(frame_timestamps_ns):
                frames_to_test.append(frame)

        # Pegar os 5 melhores frames únicos
        frames_to_test = sorted(frames_to_test)[:5]

        print("\n" + "="*60)
        print(f"MELHORES FRAMES PARA TESTAR: {frames_to_test}")

        return frames_to_test

    else:
        print("\n❌ Nenhum ponto GPS válido encontrado com frames correspondentes")
        return []


if __name__ == "__main__":
    frames = find_leon_closest_frames()

    if frames:
        print(f"\n✅ Use estes frames para teste de projeção GPS:")
        for f in frames:
            print(f"   Frame {f}")
    else:
        print("\n❌ Não foi possível encontrar frames válidos")