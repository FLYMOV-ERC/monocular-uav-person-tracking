#!/usr/bin/env python3
"""
Encontra o momento de decolagem no arquivo ULG
Procura pela primeira mudança significativa na altitude
"""

from pyulog import ULog
import numpy as np
import pandas as pd
import json

def find_takeoff_in_ulg(ulg_path):
    """
    Encontra o momento de decolagem analisando altitude
    """
    print("="*70)
    print("ANÁLISE DE DECOLAGEM NO ULG")
    print("="*70)

    ulog = ULog(ulg_path)

    # Usar vehicle_local_position para melhor resolução temporal (10Hz)
    local_pos = ulog.get_dataset('vehicle_local_position')

    timestamps = local_pos.data['timestamp']
    z_values = -local_pos.data['z']  # Negativo porque z é para baixo no NED

    print(f"\n1. Dados de altitude (vehicle_local_position):")
    print(f"   Amostras: {len(z_values)}")
    print(f"   Taxa: 10 Hz")
    print(f"   Duração: {(timestamps[-1] - timestamps[0])/1e6:.1f} segundos")

    # Encontrar primeira mudança significativa na altitude
    # Considerar decolagem quando altitude aumenta mais de 0.2m

    print(f"\n2. Analisando mudanças de altitude...")

    # Calcular diferença de altitude
    altitude_threshold = 0.2  # metros
    ground_altitude = np.median(z_values[:100])  # Primeiras 10 segundos

    print(f"   Altitude no solo (média): {ground_altitude:.2f} m")

    # Encontrar primeiro ponto onde altitude sobe significativamente
    takeoff_idx = None
    for i in range(100, len(z_values)):
        if z_values[i] - ground_altitude > altitude_threshold:
            takeoff_idx = i
            break

    if takeoff_idx:
        takeoff_timestamp_us = timestamps[takeoff_idx]
        takeoff_timestamp_s = takeoff_timestamp_us / 1e6
        takeoff_altitude = z_values[takeoff_idx]

        print(f"\n3. DECOLAGEM DETECTADA:")
        print(f"   Índice: {takeoff_idx}")
        print(f"   Timestamp: {takeoff_timestamp_us} µs")
        print(f"   Timestamp: {takeoff_timestamp_s:.3f} segundos")
        print(f"   Altitude: {takeoff_altitude:.2f} m")

        # Mostrar contexto (antes e depois)
        print(f"\n4. Contexto da decolagem (±2 segundos):")
        for i in range(max(0, takeoff_idx-20), min(len(timestamps), takeoff_idx+21), 5):
            t_s = timestamps[i] / 1e6
            alt = z_values[i]
            delta_t = (timestamps[i] - takeoff_timestamp_us) / 1e6
            marker = " <-- DECOLAGEM" if i == takeoff_idx else ""
            print(f"   t={t_s:7.3f}s (Δt={delta_t:+6.2f}s): altitude={alt:6.2f}m{marker}")

        # Verificar também vehicle_global_position
        print(f"\n5. Verificando vehicle_global_position...")
        global_pos = ulog.get_dataset('vehicle_global_position')

        # Encontrar timestamp correspondente
        gps_timestamps = global_pos.data['timestamp']
        gps_altitudes = global_pos.data['alt']

        # Achar GPS mais próximo do momento de decolagem
        gps_idx = np.argmin(np.abs(gps_timestamps - takeoff_timestamp_us))

        print(f"   GPS timestamp: {gps_timestamps[gps_idx]} µs")
        print(f"   GPS altitude: {gps_altitudes[gps_idx]:.2f} m")

        # Verificar armed status
        print(f"\n6. Verificando status de armamento...")
        if 'actuator_armed' in [d.name for d in ulog.data_list]:
            armed = ulog.get_dataset('actuator_armed')
            armed_timestamps = armed.data['timestamp']
            armed_status = armed.data['armed']

            # Encontrar quando foi armado
            armed_idx = np.where(armed_status == 1)[0]
            if len(armed_idx) > 0:
                first_armed = armed_idx[0]
                armed_time = armed_timestamps[first_armed] / 1e6
                print(f"   Drone armado em: {armed_time:.3f} s")
                print(f"   Decolagem em: {takeoff_timestamp_s:.3f} s")
                print(f"   Delay após armar: {takeoff_timestamp_s - armed_time:.1f} s")

        return takeoff_timestamp_us, takeoff_altitude

    else:
        print("\n❌ Decolagem não detectada!")
        return None, None


def sync_with_video_frame(ulg_takeoff_timestamp_us, video_takeoff_frame=290):
    """
    Sincroniza ULG com vídeo usando o momento de decolagem
    """
    print("\n" + "="*70)
    print("SINCRONIZAÇÃO COM VÍDEO")
    print("="*70)

    # Carregar timestamps do vídeo
    metadata_path = "data/multi-view-dataset/data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"

    frame_timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                frame_timestamps.append(data['server_capture_utc_ns'])

    frame_timestamps = np.array(frame_timestamps)

    print(f"\n1. Vídeo:")
    print(f"   Total de frames: {len(frame_timestamps)}")
    print(f"   Frame de decolagem (visual): {video_takeoff_frame}")

    # Timestamp do frame de decolagem
    video_takeoff_timestamp_ns = frame_timestamps[video_takeoff_frame]
    video_takeoff_timestamp_us = video_takeoff_timestamp_ns / 1000

    print(f"   Timestamp do frame {video_takeoff_frame}: {video_takeoff_timestamp_ns} ns")
    print(f"   Timestamp do frame {video_takeoff_frame}: {video_takeoff_timestamp_us:.0f} µs")

    # Calcular offset
    offset_us = video_takeoff_timestamp_us - ulg_takeoff_timestamp_us
    offset_s = offset_us / 1e6

    print(f"\n2. Sincronização:")
    print(f"   ULG decolagem: {ulg_takeoff_timestamp_us} µs")
    print(f"   Vídeo frame {video_takeoff_frame}: {video_takeoff_timestamp_us:.0f} µs")
    print(f"   OFFSET: {offset_us:.0f} µs ({offset_s:.3f} segundos)")

    print(f"\n3. Fórmula de conversão:")
    print(f"   video_timestamp = ulg_timestamp + {offset_us:.0f}")
    print(f"   frame = (video_timestamp_ns - first_frame_timestamp_ns) / frame_period_ns")

    # Verificar alguns pontos
    print(f"\n4. Verificação:")

    # Frame 0 do vídeo
    frame0_ns = frame_timestamps[0]
    ulg_time_frame0 = (frame0_ns / 1000) - offset_us
    print(f"   Frame 0: ULG time = {ulg_time_frame0:.0f} µs")

    # Frame 290 (decolagem)
    print(f"   Frame {video_takeoff_frame}: ULG time = {ulg_takeoff_timestamp_us} µs (decolagem)")

    # Último frame
    last_frame_ns = frame_timestamps[-1]
    ulg_time_last = (last_frame_ns / 1000) - offset_us
    print(f"   Frame {len(frame_timestamps)-1}: ULG time = {ulg_time_last:.0f} µs")

    return offset_us


def main():
    # Arquivo ULG do drone blue
    ulg_path = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"

    # Encontrar momento de decolagem no ULG
    takeoff_timestamp, takeoff_altitude = find_takeoff_in_ulg(ulg_path)

    if takeoff_timestamp:
        # Sincronizar com frame 290 do vídeo
        offset = sync_with_video_frame(takeoff_timestamp, video_takeoff_frame=290)

        print("\n" + "="*70)
        print("RESULTADO FINAL")
        print("="*70)
        print(f"\n✅ Sincronização estabelecida!")
        print(f"   Decolagem no ULG: {takeoff_timestamp} µs")
        print(f"   Decolagem no vídeo: Frame 290")
        print(f"   Offset para sincronização: {offset:.0f} µs")
        print(f"\n   Para converter ULG → Frame:")
        print(f"   1. Adicionar {offset:.0f} ao timestamp ULG (em µs)")
        print(f"   2. Converter para nanosegundos (×1000)")
        print(f"   3. Calcular frame baseado em timestamps do vídeo")

        return takeoff_timestamp, offset

    return None, None


if __name__ == "__main__":
    takeoff_ts, offset = main()