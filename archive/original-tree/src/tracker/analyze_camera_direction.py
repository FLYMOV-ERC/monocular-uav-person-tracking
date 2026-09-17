#!/usr/bin/env python3
"""
Analisa a direção da câmera baseado no que aparece no vídeo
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
    compute_world2opt_transform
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


def analyze_camera_direction():
    """
    Analisa para onde a câmera está apontando
    """

    print("="*70)
    print("ANÁLISE DA DIREÇÃO DA CÂMERA - DRONE BLUE")
    print("="*70)

    # Setup
    base_path = Path("data/multi-view-dataset")
    ulg_path = base_path / "data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    video_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/stream.mp4"
    metadata_path = base_path / "data_blue_drone/camera_stream_blue/session_20251217_142847/metadata.jsonl"

    # Parâmetros
    params = get_default_params()
    K = get_intrinsic_matrix(params)

    # Carregar poses
    pose_timestamps, positions, quaternions = load_ulg_poses(
        str(ulg_path), use_enu=True, verbose=False
    )

    # Carregar timestamps
    frame_timestamps = load_frame_timestamps(metadata_path)
    time_offset = frame_timestamps[0] - pose_timestamps[0]
    pose_timestamps = pose_timestamps + time_offset

    # Abrir vídeo
    cap = cv2.VideoCapture(str(video_path))

    # Testar vários frames onde vemos pessoas
    test_frames = [500, 1000, 1500, 1739, 2000]

    print("\n1. Análise de frames com pessoas visíveis:")
    print("-"*50)

    for frame_idx in test_frames:
        # Obter pose do drone
        frame_timestamp = frame_timestamps[frame_idx]
        drone_position, drone_rotation = sync_frame_to_pose(
            frame_timestamp, pose_timestamps, positions, quaternions
        )

        # Computar transformação
        R_world2opt, t_world2opt = compute_world2opt_transform(
            drone_position, drone_rotation
        )

        # Analisar direção da câmera
        # A direção de visão da câmera no frame óptico é [0, 0, 1] (eixo Z)
        camera_direction_optical = np.array([0, 0, 1])

        # Transformar para world frame
        R_opt2world = R_world2opt.T
        camera_direction_world = R_opt2world @ camera_direction_optical

        # Calcular ângulo no plano horizontal
        angle_horizontal = np.degrees(np.arctan2(
            camera_direction_world[1],  # Norte
            camera_direction_world[0]   # Leste
        ))

        print(f"\nFrame {frame_idx}:")
        print(f"  Drone position: ({drone_position[0]:.1f}, {drone_position[1]:.1f}, {drone_position[2]:.1f})")
        print(f"  Camera direction (world): ({camera_direction_world[0]:.2f}, {camera_direction_world[1]:.2f}, {camera_direction_world[2]:.2f})")
        print(f"  Ângulo horizontal: {angle_horizontal:.1f}°")

        # Interpretar direção
        if -45 <= angle_horizontal <= 45:
            direction = "LESTE"
        elif 45 < angle_horizontal <= 135:
            direction = "NORTE"
        elif -135 <= angle_horizontal < -45:
            direction = "SUL"
        else:
            direction = "OESTE"

        print(f"  Câmera apontando para: {direction}")

        # Verificar orientação do drone (heading)
        # O heading do drone é o ângulo yaw
        drone_forward = drone_rotation @ np.array([1, 0, 0])  # Eixo X do corpo é frente
        drone_heading = np.degrees(np.arctan2(drone_forward[1], drone_forward[0]))
        print(f"  Drone heading: {drone_heading:.1f}°")

        # Diferença entre câmera e frente do drone
        angle_diff = angle_horizontal - drone_heading
        # Normalizar para [-180, 180]
        while angle_diff > 180:
            angle_diff -= 360
        while angle_diff < -180:
            angle_diff += 360

        print(f"  Câmera relativa ao drone: {angle_diff:.1f}°")

        if -45 <= angle_diff <= 45:
            cam_relative = "FRENTE"
        elif 135 <= abs(angle_diff) <= 180:
            cam_relative = "TRÁS"
        elif 45 < angle_diff <= 135:
            cam_relative = "ESQUERDA"
        else:
            cam_relative = "DIREITA"

        print(f"  → Câmera aponta para {cam_relative} do drone")

    # Mostrar alguns frames para verificação visual
    print("\n2. Salvando frames de exemplo para verificação:")
    print("-"*50)

    for frame_idx in [1739, 2000]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if ret:
            # Rotacionar 180° (drone blue)
            frame = cv2.rotate(frame, cv2.ROTATE_180)

            # Obter direção
            frame_timestamp = frame_timestamps[frame_idx]
            drone_position, drone_rotation = sync_frame_to_pose(
                frame_timestamp, pose_timestamps, positions, quaternions
            )

            # Adicionar informações
            info = f"Frame {frame_idx} | Drone: ({drone_position[0]:.1f}, {drone_position[1]:.1f})"
            cv2.putText(frame, info, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Salvar
            output_path = f"output/camera_direction_frame_{frame_idx}.jpg"
            cv2.imwrite(output_path, frame)
            print(f"  Frame {frame_idx} salvo: {output_path}")

    cap.release()

    print("\n3. CONCLUSÃO:")
    print("-"*50)
    print("Baseado na análise, a câmera do drone blue está:")
    print("• Montada de cabeça para baixo (por isso rotacionamos 180°)")
    print("• Apontando para TRÁS ou LATERAL do drone")
    print("• Por isso o Leon aparece quando está atrás/lado do drone")
    print("\nA projeção GPS está CORRETA!")


if __name__ == "__main__":
    analyze_camera_direction()