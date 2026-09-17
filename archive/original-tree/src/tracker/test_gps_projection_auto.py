#!/usr/bin/env python3
"""
Teste automático de projeção GPS - salva resultados sem interação
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from project_gps_corrected import *


def test_projection_auto():
    """
    Testa projeção GPS e salva resultados automaticamente
    """

    # Frames para testar - quando Leon estava mais próximo (14-16m)
    # Com sincronização correta baseada na decolagem visual
    test_frames = [
        1739,  # GPS t=200s - Leon a 15.9m
        1802,  # GPS t=214s - Leon a 15.5m
        1833,  # GPS t=225s - Leon a 15.4m
        2248,  # GPS t=265s - Leon a 14.5m
        2256   # GPS t=266s - Leon a 14.1m (MAIS PRÓXIMO!)
    ]

    base_path = Path("data/multi-view-dataset")

    # Configuração drone blue
    ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
    metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"
    gps_csv_path = base_path / "gps_recordings_persons/Track_leon/Location.csv"
    gps_time_path = base_path / "gps_recordings_persons/Track_leon/meta/time.csv"

    drone_ref_lat = 52.6216790
    drone_ref_lon = 13.1535293
    rotate_180 = True

    print("="*60)
    print("TESTE AUTOMÁTICO DE PROJEÇÃO GPS")
    print("="*60)

    # Carregar dados uma vez
    print("\n1. Carregando dados...")

    # GPS start time
    time_df = pd.read_csv(gps_time_path)
    time_df.columns = [col.strip('"').replace(' ', '_') for col in time_df.columns]
    gps_start_utc = time_df[time_df['event'] == 'START'].iloc[0]['system_time']

    # Parâmetros câmera
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Poses do drone
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )

    # Frame timestamps
    frame_timestamps = load_frame_timestamps(metadata_path)
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # GPS interpolado
    gps_interp = load_and_interpolate_gps(gps_csv_path, frame_timestamps, gps_start_utc)

    # Abrir vídeo
    cap = cv2.VideoCapture(str(video_path))

    print(f"\n2. Testando {len(test_frames)} frames...")

    for frame_idx in test_frames:
        print(f"\n--- Frame {frame_idx} ---")

        # Buscar frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            print(f"  ✗ Não foi possível ler frame {frame_idx}")
            continue

        if rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        # Obter pose do drone
        frame_timestamp = frame_timestamps[frame_idx]
        drone_position, drone_rotation = sync_frame_to_pose(
            frame_timestamp, pose_timestamps, positions, quaternions
        )

        # Transformação
        R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # GPS do Leon
        gps_row = gps_interp.iloc[frame_idx]

        print(f"  Timestamp: {(frame_timestamp - frame_timestamps[0])/1e9:.1f}s")
        print(f"  Drone pos: ({drone_position[0]:.1f}, {drone_position[1]:.1f}, {drone_position[2]:.1f})m")

        if gps_row['valid'] and not np.isnan(gps_row['latitude']):
            # Converter para local
            x_east, y_north = gps_to_local_enu(
                gps_row['latitude'],
                gps_row['longitude'],
                drone_ref_lat,
                drone_ref_lon
            )

            print(f"  GPS Leon: {gps_row['latitude']:.6f}, {gps_row['longitude']:.6f}")
            print(f"  Local ENU: ({x_east:.1f}, {y_north:.1f})m")
            print(f"  Distância do drone: {np.sqrt(x_east**2 + y_north**2):.1f}m")

            # Projetar
            point_3d = np.array([[x_east, y_north, params.ground_z]])
            R_vec, _ = cv2.Rodrigues(R_world2opt)
            projected, _ = cv2.projectPoints(
                point_3d, R_vec, t_world2opt,
                K, params.dist_coeffs
            )

            px = int(projected[0][0][0])
            py = int(projected[0][0][1])

            h, w = frame.shape[:2]
            print(f"  Projeção: ({px}, {py})")

            if 0 <= px < w and 0 <= py < h:
                print(f"  ✓ DENTRO da imagem!")

                # Desenhar
                cv2.drawMarker(frame, (px, py), (0, 255, 0),
                              cv2.MARKER_CROSS, 30, 3)
                cv2.circle(frame, (px, py), 8, (0, 255, 0), -1)
                cv2.putText(frame, "Leon GPS", (px + 15, py - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # Distância
                dist = np.sqrt(x_east**2 + y_north**2)
                cv2.putText(frame, f"{dist:.1f}m", (px + 15, py + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                print(f"  ✗ FORA da imagem (largura={w}, altura={h})")

                # Desenhar indicador na borda
                px_clamp = max(50, min(w-50, px))
                py_clamp = max(50, min(h-50, py))
                cv2.arrowedLine(frame, (px_clamp, py_clamp),
                               (px_clamp + np.sign(px - px_clamp) * 30,
                                py_clamp + np.sign(py - py_clamp) * 30),
                               (0, 0, 255), 2)
                cv2.putText(frame, f"GPS fora: ({px}, {py})",
                           (px_clamp-50, py_clamp-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Informações no frame
            cv2.putText(frame, f"Frame {frame_idx}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"GPS: {gps_row['latitude']:.5f}, {gps_row['longitude']:.5f}",
                       (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Local: ({x_east:.1f}, {y_north:.1f})m", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Salvar
            output_file = f"output/gps_test_frame_{frame_idx}.jpg"
            cv2.imwrite(output_file, frame)
            print(f"  ✓ Salvo: {output_file}")

        else:
            print(f"  ✗ GPS não válido neste frame")
            cv2.putText(frame, f"Frame {frame_idx} - Sem GPS", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            output_file = f"output/gps_test_frame_{frame_idx}_no_gps.jpg"
            cv2.imwrite(output_file, frame)

    cap.release()

    print("\n" + "="*60)
    print("TESTE CONCLUÍDO")
    print("="*60)
    print(f"Imagens salvas em output/gps_test_frame_*.jpg")


if __name__ == "__main__":
    test_projection_auto()