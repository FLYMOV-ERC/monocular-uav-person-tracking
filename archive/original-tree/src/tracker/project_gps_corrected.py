#!/usr/bin/env python3
"""
Projeção GPS Corrigida - Projeta GPS do Leon no vídeo do drone
Usa a posição do drone como referência para coordenadas locais
"""

import numpy as np
import cv2
import json
import pandas as pd
from pathlib import Path
import sys
import os
from scipy.interpolate import interp1d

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


def load_and_interpolate_gps(gps_csv_path, frame_timestamps, gps_start_utc):
    """
    Carrega dados GPS e interpola para timestamps dos frames
    """
    # Ler CSV do Leon
    gps_df = pd.read_csv(gps_csv_path)
    gps_df.columns = [col.strip('"').replace(' ', '_').replace('(', '').replace(')', '') for col in gps_df.columns]

    # Filtrar pontos válidos
    valid_mask = ~(gps_df['Latitude_°'].isna() | gps_df['Longitude_°'].isna())
    valid_gps = gps_df[valid_mask].copy()

    if len(valid_gps) < 2:
        print("Dados GPS insuficientes")
        return None

    # Timestamps GPS em nanosegundos
    gps_times_ns = (gps_start_utc + valid_gps['Time_s'].values) * 1e9

    # Criar interpoladores
    interp_lat = interp1d(gps_times_ns, valid_gps['Latitude_°'].values,
                          kind='linear', bounds_error=False, fill_value=np.nan)
    interp_lon = interp1d(gps_times_ns, valid_gps['Longitude_°'].values,
                          kind='linear', bounds_error=False, fill_value=np.nan)

    # Interpolar para timestamps dos frames
    interp_data = pd.DataFrame({
        'timestamp_ns': frame_timestamps,
        'latitude': interp_lat(frame_timestamps),
        'longitude': interp_lon(frame_timestamps)
    })

    # Marcar frames válidos (dentro do range GPS)
    interp_data['valid'] = (
        (frame_timestamps >= gps_times_ns.min()) &
        (frame_timestamps <= gps_times_ns.max())
    )

    print(f"GPS interpolado: {interp_data['valid'].sum()} frames válidos de {len(frame_timestamps)}")

    return interp_data


def gps_to_local_enu(lat, lon, ref_lat, ref_lon):
    """
    Converte GPS (lat/lon) para coordenadas locais ENU (East-North-Up)
    usando a posição do drone como referência
    """
    R_earth = 6371000  # metros

    # Fatores de escala
    lat_to_meters = R_earth * np.pi / 180.0
    lon_to_meters = lat_to_meters * np.cos(np.radians(ref_lat))

    # Coordenadas locais ENU
    x_east = (lon - ref_lon) * lon_to_meters
    y_north = (lat - ref_lat) * lat_to_meters

    return x_east, y_north


def project_gps_corrected(frame_idx=500, drone='blue', show_trail=True, save_video=False):
    """
    Projeta GPS corrigido no vídeo
    """

    print("="*60)
    print(f"PROJEÇÃO GPS CORRIGIDA - Frame {frame_idx}")
    print("="*60)

    # Configurar caminhos
    base_path = Path("data/multi-view-dataset")

    if drone == 'blue':
        ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
        video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
        metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
        rotate_180 = True
        # Posição de referência do drone Blue (do CSV)
        drone_ref_lat = 52.6216790
        drone_ref_lon = 13.1535293
    else:
        ulg_path = base_path / "data_white_drone/log_42_2025-12-17-15-34-42.ulg"
        video_path = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/stream.mp4"
        metadata_path = base_path / "data_white_drone/camera_recordings_stream_white/session_20251217_142844/metadata.jsonl"
        rotate_180 = False
        # Posição de referência do drone White
        drone_ref_lat = 52.6215931
        drone_ref_lon = 13.1534615

    # GPS do Leon
    gps_csv_path = base_path / "gps_recordings_persons/Track_leon/Location.csv"
    gps_time_path = base_path / "gps_recordings_persons/Track_leon/meta/time.csv"

    print(f"\n1. Usando referência do drone {drone}:")
    print(f"   Lat: {drone_ref_lat:.7f}°")
    print(f"   Lon: {drone_ref_lon:.7f}°")

    # Carregar timestamps GPS
    time_df = pd.read_csv(gps_time_path)
    time_df.columns = [col.strip('"').replace(' ', '_') for col in time_df.columns]
    gps_start_utc = time_df[time_df['event'] == 'START'].iloc[0]['system_time']
    print(f"\n2. GPS start time: {gps_start_utc} ({pd.Timestamp(gps_start_utc, unit='s')})")

    # Carregar parâmetros da câmera
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Carregar poses do drone
    print("\n3. Carregando poses do drone...")
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )
    print(f"   ✓ {len(pose_timestamps)} poses carregadas")

    # Carregar timestamps dos frames
    frame_timestamps = load_frame_timestamps(metadata_path)
    print(f"   ✓ {len(frame_timestamps)} frames no vídeo")

    # Alinhar timestamps
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Interpolar GPS do Leon
    print("\n4. Interpolando GPS do Leon...")
    gps_interp = load_and_interpolate_gps(gps_csv_path, frame_timestamps, gps_start_utc)

    if gps_interp is None:
        print("Erro ao carregar GPS")
        return

    # Abrir vídeo
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('output/gps_projection_corrected.avi', fourcc, fps,
                              (int(cap.get(3)), int(cap.get(4))))

    # Trail storage
    trail_points = []
    max_trail = 50

    # Processar frames
    start_frame = max(0, frame_idx - 100) if save_video else frame_idx
    end_frame = min(len(frame_timestamps), frame_idx + 500) if save_video else frame_idx + 1

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for frame_num in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break

        if rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Obter timestamp e pose do drone
        frame_timestamp = frame_timestamps[frame_num]
        drone_position, drone_rotation = sync_frame_to_pose(
            frame_timestamp, pose_timestamps, positions, quaternions
        )

        # Computar transformação
        R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # Obter GPS interpolado do Leon
        gps_row = gps_interp.iloc[frame_num]

        if gps_row['valid'] and not np.isnan(gps_row['latitude']):
            # Converter GPS para coordenadas locais ENU
            # IMPORTANTE: Usar posição do drone como referência!
            x_east, y_north = gps_to_local_enu(
                gps_row['latitude'],
                gps_row['longitude'],
                drone_ref_lat,
                drone_ref_lon
            )

            # Ponto 3D no mundo (pessoa no chão)
            point_3d = np.array([[x_east, y_north, params.ground_z]])

            # Projetar para pixel
            R_vec, _ = cv2.Rodrigues(R_world2opt)
            projected, _ = cv2.projectPoints(
                point_3d, R_vec, t_world2opt,
                K, params.dist_coeffs
            )

            px = int(projected[0][0][0])
            py = int(projected[0][0][1])

            # Verificar se está dentro da imagem
            h, w = frame.shape[:2]
            if 0 <= px < w and 0 <= py < h:
                # Adicionar ao trail
                trail_points.append((px, py))
                if len(trail_points) > max_trail:
                    trail_points.pop(0)

                # Desenhar trail
                if show_trail and len(trail_points) > 1:
                    for i in range(1, len(trail_points)):
                        alpha = i / len(trail_points)
                        color = (0, int(255 * alpha), 0)
                        cv2.line(frame, trail_points[i-1], trail_points[i], color, 2)

                # Desenhar marcador GPS
                cv2.drawMarker(frame, (px, py), (0, 255, 0),
                              cv2.MARKER_CROSS, 20, 3)
                cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

                # Label
                cv2.putText(frame, "Leon GPS", (px + 15, py - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Info sobre distância
                dist_to_drone = np.sqrt(x_east**2 + y_north**2)
                info = f"Dist: {dist_to_drone:.1f}m"
                cv2.putText(frame, info, (px + 15, py + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Adicionar informações do frame
        info_text = [
            f"Frame {frame_num} | Time: {(frame_timestamp - frame_timestamps[0])/1e9:.1f}s",
            f"Drone: ({drone_position[0]:.1f}, {drone_position[1]:.1f}, {drone_position[2]:.1f})m",
        ]

        if gps_row['valid'] and not np.isnan(gps_row['latitude']):
            info_text.append(f"GPS: {gps_row['latitude']:.6f}, {gps_row['longitude']:.6f}")
            info_text.append(f"Local: ({x_east:.1f}, {y_north:.1f})m")

        for i, text in enumerate(info_text):
            cv2.putText(frame, text, (10, 30 + i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Mostrar ou salvar
        if save_video:
            out.write(frame)
            if frame_num % 30 == 0:
                print(f"Processando frame {frame_num}/{end_frame}")
        else:
            cv2.imshow("GPS Projection Corrected", frame)
            print(f"\nFrame {frame_num}:")
            print(f"  GPS válido: {gps_row['valid']}")
            if gps_row['valid']:
                print(f"  Posição GPS: {gps_row['latitude']:.6f}, {gps_row['longitude']:.6f}")
                print(f"  Local ENU: ({x_east:.1f}, {y_north:.1f})m")
                print(f"  Pixel: ({px}, {py})")
            print("\nPressione 'q' para sair, 's' para salvar, qualquer tecla para continuar")

            key = cv2.waitKey(0) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f"output/gps_frame_{frame_num}.jpg", frame)
                print(f"Salvo: output/gps_frame_{frame_num}.jpg")

    cap.release()
    if save_video:
        out.release()
        print(f"\n✓ Vídeo salvo: output/gps_projection_corrected.avi")

    cv2.destroyAllWindows()


def test_specific_frames():
    """
    Testa frames específicos onde Leon deveria estar visível
    """
    # Frames onde o GPS mostra Leon próximo (final da caminhada)
    test_frames = [2800, 2850, 2900, 2950]  # Próximo ao final do GPS

    for frame in test_frames:
        print(f"\n\nTestando frame {frame}...")
        project_gps_corrected(frame, drone='blue', show_trail=True, save_video=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Projeção GPS corrigida')
    parser.add_argument('--frame', type=int, default=2900,
                        help='Frame para testar (default: 2900 - próximo ao fim do GPS)')
    parser.add_argument('--drone', type=str, default='blue',
                        choices=['blue', 'white'],
                        help='Qual drone usar')
    parser.add_argument('--video', action='store_true',
                        help='Salvar vídeo ao invés de mostrar frames')
    parser.add_argument('--test', action='store_true',
                        help='Testar vários frames específicos')

    args = parser.parse_args()

    if args.test:
        test_specific_frames()
    else:
        project_gps_corrected(args.frame, args.drone, show_trail=True, save_video=args.video)