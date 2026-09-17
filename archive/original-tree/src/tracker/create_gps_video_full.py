#!/usr/bin/env python3
"""
Cria vídeo COMPLETO com projeção GPS do Leon - CORRIGIDO
"""

import numpy as np
import cv2
import json
import pandas as pd
from pathlib import Path
import sys
import os
from scipy.interpolate import interp1d
import argparse

sys.path.append(os.path.dirname(__file__))

from ulg_parser import load_ulg_poses
from multi_target_tracking_ulg import (
    get_default_params,
    get_intrinsic_matrix,
    sync_frame_to_pose,
    compute_world2opt_transform
)


def load_frame_timestamps(metadata_path):
    """Load frame timestamps from metadata.jsonl"""
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)


def gps_to_local_enu(lat, lon, ref_lat, ref_lon):
    """Converte GPS para coordenadas locais ENU"""
    R_earth = 6371000
    lat_to_meters = R_earth * np.pi / 180.0
    lon_to_meters = lat_to_meters * np.cos(np.radians(ref_lat))
    x_east = (lon - ref_lon) * lon_to_meters
    y_north = (lat - ref_lat) * lat_to_meters
    return x_east, y_north


def create_gps_video_full(gps_delay_seconds=2.0):
    """
    Cria vídeo COMPLETO com projeção GPS com ajuste de sincronização

    Args:
        gps_delay_seconds: Atraso do GPS em segundos (positivo = GPS está adiantado)
    """

    print("="*60)
    print("CRIANDO VÍDEO COMPLETO COM PROJEÇÃO GPS")
    print("="*60)

    if gps_delay_seconds != 0:
        print(f"\n⚠️ AJUSTE DE SINCRONIZAÇÃO: {gps_delay_seconds:.2f} segundos")
        if gps_delay_seconds > 0:
            print(f"   → GPS será ATRASADO em {gps_delay_seconds:.2f}s")
        else:
            print(f"   → GPS será ADIANTADO em {-gps_delay_seconds:.2f}s")

    # Configuração
    base_path = Path("data/multi-view-dataset")

    # Drone blue
    ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
    metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
    rotate_180 = True

    # Referência do drone
    drone_ref_lat = 52.6216790
    drone_ref_lon = 13.1535293

    # GPS do Leon
    gps_csv = base_path / "gps_recordings_persons/Track_leon/Location.csv"
    gps_time_csv = base_path / "gps_recordings_persons/Track_leon/meta/time.csv"

    print("\n1. Carregando dados...")

    # GPS do Leon
    gps_df = pd.read_csv(gps_csv)
    gps_df.columns = [col.strip('"').replace(' ', '_').replace('(', '').replace(')', '') for col in gps_df.columns]

    # GPS start time
    time_df = pd.read_csv(gps_time_csv)
    time_df.columns = [col.strip('"').replace(' ', '_') for col in time_df.columns]
    gps_start_utc = time_df[time_df['event'] == 'START'].iloc[0]['system_time']

    # Filtrar GPS válidos
    valid_mask = ~(gps_df['Latitude_°'].isna() | gps_df['Longitude_°'].isna())
    valid_gps = gps_df[valid_mask].copy()

    # Converter para coordenadas locais
    valid_gps['x_local'], valid_gps['y_local'] = zip(*[
        gps_to_local_enu(lat, lon, drone_ref_lat, drone_ref_lon)
        for lat, lon in zip(valid_gps['Latitude_°'], valid_gps['Longitude_°'])
    ])

    print(f"   GPS pontos válidos: {len(valid_gps)}")

    # Parâmetros câmera
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Poses do drone
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )
    print(f"   Poses do drone: {len(pose_timestamps)}")

    # Frame timestamps
    frame_timestamps = load_frame_timestamps(metadata_path)
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Criar interpoladores GPS
    # APLICAR AJUSTE DE SINCRONIZAÇÃO AQUI
    gps_times_ns = (gps_start_utc + valid_gps['Time_s'].values) * 1e9

    # Ajustar timestamps do GPS (atrasar GPS se delay > 0)
    gps_times_ns_adjusted = gps_times_ns + (gps_delay_seconds * 1e9)

    interp_lat = interp1d(gps_times_ns_adjusted, valid_gps['Latitude_°'].values,
                          kind='linear', bounds_error=False, fill_value=np.nan)
    interp_lon = interp1d(gps_times_ns_adjusted, valid_gps['Longitude_°'].values,
                          kind='linear', bounds_error=False, fill_value=np.nan)

    # Abrir vídeo ORIGINAL
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("❌ Erro ao abrir vídeo!")
        return

    # Obter propriedades do vídeo ORIGINAL
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n2. Configuração do vídeo:")
    print(f"   Resolução: {width}x{height}")
    print(f"   FPS original: {fps_original}")
    print(f"   Total de frames: {total_frames}")
    print(f"   Duração total: {total_frames/fps_original:.1f} segundos")

    # Criar vídeo de saída COM MESMO FPS DO ORIGINAL
    fourcc = cv2.VideoWriter_fourcc(*'XVID')

    # Nome do arquivo
    if gps_delay_seconds == 0:
        out_path = 'output/gps_projection_full_video.avi'
    else:
        delay_str = f"delay_{gps_delay_seconds:.1f}s".replace('.', '_')
        out_path = f'output/gps_projection_full_video_{delay_str}.avi'

    # IMPORTANTE: Usar FPS original
    out = cv2.VideoWriter(out_path, fourcc, fps_original, (width, height))

    if not out.isOpened():
        print("❌ Erro ao criar vídeo de saída!")
        cap.release()
        return

    # Trail storage
    trail_points = []
    max_trail_length = int(fps_original * 2)  # Trail de 2 segundos

    # Processar TODOS os frames
    print("\n3. Processando TODOS os frames...")
    print(f"   Isto pode demorar alguns minutos para {total_frames} frames...")

    frames_processed = 0
    frames_with_gps = 0
    frames_written = 0

    # Processar frame por frame
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx = frames_processed

        if rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Verificar se temos timestamp para este frame
        if frame_idx < len(frame_timestamps):
            # Obter timestamp e pose do drone
            frame_timestamp = frame_timestamps[frame_idx]

            # Sync com pose do drone
            drone_position, drone_rotation = sync_frame_to_pose(
                frame_timestamp, pose_timestamps, positions, quaternions
            )

            # Computar transformação
            R_world2opt, t_world2opt = compute_world2opt_transform(
                drone_position, drone_rotation
            )

            # Interpolar GPS do Leon (com ajuste de sincronização já aplicado)
            gps_lat = interp_lat(frame_timestamp)
            gps_lon = interp_lon(frame_timestamp)

            if not np.isnan(gps_lat) and not np.isnan(gps_lon):
                frames_with_gps += 1

                # Converter para local
                x_east, y_north = gps_to_local_enu(
                    gps_lat, gps_lon,
                    drone_ref_lat, drone_ref_lon
                )

                # Projetar para pixel
                point_3d = np.array([[x_east, y_north, params.ground_z]])
                R_vec, _ = cv2.Rodrigues(R_world2opt)
                projected, _ = cv2.projectPoints(
                    point_3d, R_vec, t_world2opt,
                    K, params.dist_coeffs
                )

                px = int(projected[0][0][0])
                py = int(projected[0][0][1])

                # Adicionar ao trail
                if 0 <= px < width and 0 <= py < height:
                    trail_points.append((px, py))
                    if len(trail_points) > max_trail_length:
                        trail_points.pop(0)

                    # Desenhar trail (fade effect)
                    if len(trail_points) > 1:
                        for i in range(1, len(trail_points)):
                            alpha = i / len(trail_points)
                            thickness = int(1 + alpha * 2)
                            color = (0, int(100 + 155*alpha), 0)
                            cv2.line(frame, trail_points[i-1], trail_points[i],
                                    color, thickness)

                    # Desenhar marcador GPS atual
                    cv2.drawMarker(frame, (px, py), (0, 255, 0),
                                  cv2.MARKER_CROSS, 25, 3)
                    cv2.circle(frame, (px, py), 8, (0, 255, 0), -1)

                    # Label com distância
                    dist = np.sqrt(x_east**2 + y_north**2)
                    cv2.putText(frame, f"Leon {dist:.1f}m", (px + 15, py - 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    # GPS fora da imagem - indicar direção
                    px_clamp = max(50, min(width-50, px))
                    py_clamp = max(50, min(height-50, py))

                    # Seta indicando direção
                    direction = np.array([px - px_clamp, py - py_clamp])
                    if np.linalg.norm(direction) > 0:
                        direction = direction / np.linalg.norm(direction)
                        arrow_start = (px_clamp, py_clamp)
                        arrow_end = (int(px_clamp + direction[0]*40),
                                   int(py_clamp + direction[1]*40))
                        cv2.arrowedLine(frame, arrow_start, arrow_end,
                                       (0, 150, 255), 3)

                        dist = np.sqrt(x_east**2 + y_north**2)
                        cv2.putText(frame, f"Leon {dist:.1f}m →",
                                   (px_clamp - 50, py_clamp - 20),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 255), 2)

            # Informações do frame
            current_time = (frame_timestamp - frame_timestamps[0])/1e9
            info_lines = [
                f"Frame {frame_idx} | t={current_time:.1f}s",
                f"Drone: ({drone_position[0]:.1f}, {drone_position[1]:.1f}, {drone_position[2]:.1f})m"
            ]

            # Se há ajuste de sincronização, mostrar
            if gps_delay_seconds != 0:
                info_lines.append(f"GPS sync: {gps_delay_seconds:+.1f}s")

            # Background semi-transparente para texto
            overlay = frame.copy()
            text_height = 85 if gps_delay_seconds != 0 else 65
            cv2.rectangle(overlay, (5, 5), (350, text_height), (0, 0, 0), -1)
            frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

            # Desenhar texto
            for i, text in enumerate(info_lines):
                cv2.putText(frame, text, (10, 30 + i*25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Adicionar marca d'água
        cv2.putText(frame, "GPS Ground Truth", (width-180, height-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Escrever frame no vídeo de saída
        out.write(frame)
        frames_written += 1

        frames_processed += 1

        # Progress a cada segundo de vídeo
        if frames_processed % int(fps_original) == 0:
            progress_time = frames_processed / fps_original
            progress_pct = (frames_processed / total_frames) * 100
            print(f"   {progress_pct:.0f}% | {progress_time:.0f}s de {total_frames/fps_original:.0f}s")

    # Finalizar
    cap.release()
    out.release()

    print(f"\n✅ VÍDEO COMPLETO CRIADO COM SUCESSO!")
    print(f"   Arquivo: {out_path}")
    print(f"   Duração: {frames_written/fps_original:.1f} segundos")
    print(f"   Frames processados: {frames_processed}")
    print(f"   Frames escritos: {frames_written}")
    print(f"   Frames com GPS: {frames_with_gps}")
    print(f"   FPS: {fps_original}")

    if gps_delay_seconds != 0:
        print(f"   Ajuste GPS aplicado: {gps_delay_seconds:.2f} segundos")

    print(f"\n   Para visualizar:")
    print(f"   $ vlc {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Criar vídeo completo com projeção GPS')
    parser.add_argument('--delay', type=float, default=2.0,
                        help='Delay do GPS em segundos (positivo = GPS adiantado)')

    args = parser.parse_args()

    create_gps_video_full(gps_delay_seconds=args.delay)