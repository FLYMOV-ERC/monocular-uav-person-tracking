#!/usr/bin/env python3
"""
Teste comparativo de projeção - GPS vs pontos conhecidos (tatami)
"""

import numpy as np
import cv2
import sys
import os
sys.path.append(os.path.dirname(__file__))

from ulg_parser import load_ulg_poses
from multi_target_tracking_ulg import (
    get_default_params,
    get_intrinsic_matrix,
    sync_frame_to_pose,
    compute_world2opt_transform,
    pixel_to_world_3d
)
import json
from pathlib import Path


def load_frame_timestamps(metadata_path):
    """Load frame timestamps"""
    timestamps = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                timestamps.append(data['server_capture_utc_ns'])
    return np.array(timestamps)


def test_projections(frame_idx=1739):
    """
    Testa e compara projeções de diferentes pontos
    """

    print("="*70)
    print(f"TESTE DE PROJEÇÃO - Frame {frame_idx}")
    print("="*70)

    # Setup
    base_path = Path("data/multi-view-dataset")
    ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
    metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"

    # Parâmetros
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    print(f"\n1. Parâmetros da câmera:")
    print(f"   K matrix:\n{K}")
    print(f"   Distortion: {params.dist_coeffs}")
    print(f"   Ground Z: {params.ground_z} m")

    # Carregar poses
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )

    # Carregar timestamps
    frame_timestamps = load_frame_timestamps(metadata_path)
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Obter pose do drone
    frame_timestamp = frame_timestamps[frame_idx]
    drone_position, drone_rotation = sync_frame_to_pose(
        frame_timestamp, pose_timestamps, positions, quaternions
    )

    print(f"\n2. Pose do drone no frame {frame_idx}:")
    print(f"   Posição: {drone_position}")
    print(f"   Rotação shape: {drone_rotation.shape}")

    # Computar transformação
    R_world2opt, t_world2opt = compute_world2opt_transform(
        drone_position, drone_rotation
    )

    print(f"\n3. Transformação World → Optical:")
    print(f"   R_world2opt shape: {R_world2opt.shape}")
    print(f"   t_world2opt: {t_world2opt}")

    # Testar diferentes pontos
    print(f"\n4. TESTE DE PROJEÇÃO DE PONTOS CONHECIDOS:")
    print("-"*50)

    test_points = [
        # Pontos do tatami (que sabemos que funcionam)
        {"name": "Tatami Corner 1", "world": [8.918, -1.396, params.ground_z]},
        {"name": "Tatami Corner 2", "world": [8.629, 10.628, params.ground_z]},
        {"name": "Tatami Corner 3", "world": [19.900, -1.127, params.ground_z]},
        {"name": "Tatami Corner 4", "world": [19.585, 10.709, params.ground_z]},

        # Posição do GPS do Leon no frame 1739
        {"name": "Leon GPS (frame 1739)", "world": [-13.5, -8.3, params.ground_z]},

        # Alguns pontos teste
        {"name": "Origem (0,0)", "world": [0, 0, params.ground_z]},
        {"name": "Drone position", "world": [drone_position[0], drone_position[1], params.ground_z]},
    ]

    # Abrir frame
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    if ret:
        # Rotacionar se necessário (drone blue)
        frame = cv2.rotate(frame, cv2.ROTATE_180)
        h, w = frame.shape[:2]

        print(f"\n   Imagem: {w}x{h} pixels")

        for point in test_points:
            name = point["name"]
            world_pos = np.array(point["world"])

            # Método 1: Usar cv2.projectPoints (como no GPS)
            R_vec, _ = cv2.Rodrigues(R_world2opt)
            point_3d = np.array([world_pos])

            projected, _ = cv2.projectPoints(
                point_3d,
                R_vec,
                t_world2opt,
                K,
                params.dist_coeffs
            )

            px1 = int(projected[0][0][0])
            py1 = int(projected[0][0][1])

            # Método 2: Projeção manual (similar ao pixel_to_world_3d invertido)
            # Transformar para optical frame
            X_opt = R_world2opt @ world_pos + t_world2opt

            # Projetar para pixel
            if X_opt[2] > 0:  # Z positivo (na frente da câmera)
                u_norm = X_opt[0] / X_opt[2]
                v_norm = X_opt[1] / X_opt[2]

                px2 = int(K[0, 0] * u_norm + K[0, 2])
                py2 = int(K[1, 1] * v_norm + K[1, 2])
            else:
                px2, py2 = -999, -999

            print(f"\n   {name}:")
            print(f"     World: ({world_pos[0]:.1f}, {world_pos[1]:.1f}, {world_pos[2]:.1f})")
            print(f"     Optical: ({X_opt[0]:.2f}, {X_opt[1]:.2f}, {X_opt[2]:.2f})")
            print(f"     Método 1 (cv2): ({px1}, {py1})")
            print(f"     Método 2 (manual): ({px2}, {py2})")

            in_image1 = 0 <= px1 < w and 0 <= py1 < h
            in_image2 = 0 <= px2 < w and 0 <= py2 < h

            print(f"     Na imagem (cv2): {'SIM' if in_image1 else 'NÃO'}")
            print(f"     Na imagem (manual): {'SIM' if in_image2 else 'NÃO'}")

            # Desenhar no frame
            if in_image1:
                color = (0, 255, 0) if "Leon" in name else (255, 0, 0)
                cv2.circle(frame, (px1, py1), 5, color, -1)
                cv2.putText(frame, name[:20], (px1+10, py1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Salvar resultado
        output_path = f"output/projection_test_frame_{frame_idx}.jpg"
        cv2.imwrite(output_path, frame)
        print(f"\n✓ Imagem salva: {output_path}")

        cap.release()

    # Verificar a direção da transformação
    print("\n5. VERIFICAÇÃO DA TRANSFORMAÇÃO:")
    print("-"*50)

    # Ponto na frente do drone (deve ter Z positivo no optical)
    test_front = drone_position + np.array([1, 0, 0])  # 1m na frente
    test_front_opt = R_world2opt @ test_front + t_world2opt
    print(f"Ponto 1m na frente do drone:")
    print(f"  World: {test_front}")
    print(f"  Optical: {test_front_opt}")
    print(f"  Z optical {'> 0 ✓' if test_front_opt[2] > 0 else '< 0 ✗'} (deve ser > 0)")

    # Inverter para verificar
    print("\n6. TESTE INVERSO (pixel → world):")
    print("-"*50)

    # Pegar centro da imagem
    u_center, v_center = w/2, h/2
    X_world_center = pixel_to_world_3d(
        u_center, v_center, K, params.dist_coeffs,
        R_world2opt, t_world2opt, params.ground_z, params
    )

    if X_world_center is not None:
        print(f"Centro da imagem ({u_center:.0f}, {v_center:.0f}) pixels:")
        print(f"  → Mundo: ({X_world_center[0]:.1f}, {X_world_center[1]:.1f}, {X_world_center[2]:.1f})m")

        # Distância do drone
        dist = np.linalg.norm(X_world_center[:2] - drone_position[:2])
        print(f"  → Distância do drone: {dist:.1f}m")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--frame', type=int, default=1739,
                        help='Frame para testar')

    args = parser.parse_args()
    test_projections(args.frame)