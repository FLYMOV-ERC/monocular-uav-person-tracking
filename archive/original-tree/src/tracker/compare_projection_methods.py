#!/usr/bin/env python3
"""
Compara métodos de projeção para identificar diferenças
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
    pixel_to_world_3d,
    get_transform_body2optical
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


def world_to_pixel_method1(world_point, R_world2opt, t_world2opt, K, dist_coeffs):
    """
    Método 1: Usando cv2.projectPoints (como fazemos no GPS)
    """
    R_vec, _ = cv2.Rodrigues(R_world2opt)
    point_3d = np.array([world_point])

    projected, _ = cv2.projectPoints(
        point_3d,
        R_vec,
        t_world2opt,
        K,
        dist_coeffs
    )

    px = int(projected[0][0][0])
    py = int(projected[0][0][1])

    return px, py


def world_to_pixel_method2(world_point, R_world2opt, t_world2opt, K, dist_coeffs):
    """
    Método 2: Projeção manual passo a passo
    """
    # 1. Transformar para optical frame
    X_opt = R_world2opt @ world_point + t_world2opt

    # 2. Verificar se está na frente da câmera
    if X_opt[2] <= 0:
        return None, None

    # 3. Projetar para coordenadas normalizadas
    x_norm = X_opt[0] / X_opt[2]
    y_norm = X_opt[1] / X_opt[2]

    # 4. Aplicar distorção
    r2 = x_norm**2 + y_norm**2
    r4 = r2**2
    r6 = r2**3

    k1, k2, p1, p2, k3 = dist_coeffs

    radial = 1 + k1*r2 + k2*r4 + k3*r6

    x_dist = x_norm * radial + 2*p1*x_norm*y_norm + p2*(r2 + 2*x_norm**2)
    y_dist = y_norm * radial + 2*p2*x_norm*y_norm + p1*(r2 + 2*y_norm**2)

    # 5. Converter para pixels
    px = int(K[0, 0] * x_dist + K[0, 2])
    py = int(K[1, 1] * y_dist + K[1, 2])

    return px, py


def compare_projections():
    """
    Compara diferentes métodos de projeção
    """

    print("="*70)
    print("COMPARAÇÃO DE MÉTODOS DE PROJEÇÃO")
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

    # Frame de teste
    frame_idx = 1739

    # Obter pose do drone
    frame_timestamp = frame_timestamps[frame_idx]
    drone_position, drone_rotation = sync_frame_to_pose(
        frame_timestamp, pose_timestamps, positions, quaternions
    )

    # Computar transformação
    R_world2opt, t_world2opt = compute_world2opt_transform(
        drone_position, drone_rotation
    )

    print(f"\n1. ANÁLISE DA TRANSFORMAÇÃO:")
    print("-"*50)

    # Verificar a transformação body2optical
    T_body2opt = get_transform_body2optical()
    print("Transformação Body → Optical:")
    print(T_body2opt)

    print(f"\nPosição do drone: {drone_position}")
    print(f"Rotação do drone shape: {drone_rotation.shape}")

    print(f"\nTransformação World → Optical:")
    print(f"R_world2opt:\n{R_world2opt}")
    print(f"t_world2opt: {t_world2opt}")

    # Testar projeção inversa
    print("\n2. TESTE DE PROJEÇÃO INVERSA (validação):")
    print("-"*50)

    # Pegar um pixel conhecido e ver onde projeta no mundo
    test_pixels = [
        (320, 240),  # Centro da imagem
        (100, 100),  # Canto superior esquerdo
        (540, 380),  # Canto inferior direito
    ]

    for u, v in test_pixels:
        X_world = pixel_to_world_3d(
            u, v, K, params.dist_coeffs,
            R_world2opt, t_world2opt,
            params.ground_z, params
        )

        if X_world is not None:
            print(f"\nPixel ({u}, {v}) → Mundo: ({X_world[0]:.1f}, {X_world[1]:.1f}, {X_world[2]:.1f})")

            # Agora projetar de volta
            px1, py1 = world_to_pixel_method1(X_world, R_world2opt, t_world2opt, K, params.dist_coeffs)
            px2, py2 = world_to_pixel_method2(X_world, R_world2opt, t_world2opt, K, params.dist_coeffs)

            print(f"  Reprojeção Método 1: ({px1}, {py1})")
            print(f"  Reprojeção Método 2: ({px2}, {py2})")
            print(f"  Erro Método 1: ({abs(px1-u)}, {abs(py1-v)}) pixels")
            if px2 is not None:
                print(f"  Erro Método 2: ({abs(px2-u)}, {abs(py2-v)}) pixels")

    # Testar com posição do Leon
    print("\n3. TESTE COM POSIÇÃO DO LEON:")
    print("-"*50)

    leon_world = np.array([-13.5, -8.3, params.ground_z])

    print(f"Leon posição mundo: {leon_world}")

    # Método 1 (cv2.projectPoints)
    px1, py1 = world_to_pixel_method1(leon_world, R_world2opt, t_world2opt, K, params.dist_coeffs)

    # Método 2 (manual)
    px2, py2 = world_to_pixel_method2(leon_world, R_world2opt, t_world2opt, K, params.dist_coeffs)

    print(f"\nMétodo 1 (cv2): ({px1}, {py1})")
    print(f"Método 2 (manual): ({px2}, {py2})")

    # Verificar posição no optical frame
    X_opt = R_world2opt @ leon_world + t_world2opt
    print(f"\nLeon no optical frame: ({X_opt[0]:.2f}, {X_opt[1]:.2f}, {X_opt[2]:.2f})")
    print(f"  Z > 0? {X_opt[2] > 0} (deve ser True para estar visível)")

    # Carregar e mostrar frame
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    if ret:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
        h, w = frame.shape[:2]

        print(f"\n4. VISUALIZAÇÃO:")
        print("-"*50)
        print(f"Imagem: {w}x{h}")

        # Desenhar ambos os métodos
        if 0 <= px1 < w and 0 <= py1 < h:
            cv2.circle(frame, (px1, py1), 10, (0, 255, 0), 2)  # Verde - Método 1
            cv2.putText(frame, "M1", (px1+15, py1-15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if px2 is not None and 0 <= px2 < w and 0 <= py2 < h:
            cv2.circle(frame, (px2, py2), 10, (0, 0, 255), 2)  # Vermelho - Método 2
            cv2.putText(frame, "M2", (px2+15, py2+15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Adicionar grid de referência
        # Linhas horizontais
        for y in range(0, h, 50):
            cv2.line(frame, (0, y), (w, y), (100, 100, 100), 1)
        # Linhas verticais
        for x in range(0, w, 50):
            cv2.line(frame, (x, 0), (x, h), (100, 100, 100), 1)

        # Centro
        cv2.drawMarker(frame, (w//2, h//2), (255, 255, 0), cv2.MARKER_CROSS, 20, 2)

        output_path = f"output/projection_comparison_frame_{frame_idx}.jpg"
        cv2.imwrite(output_path, frame)
        print(f"Imagem salva: {output_path}")

    cap.release()

    # Análise final
    print("\n5. ANÁLISE:")
    print("-"*50)

    if abs(px1 - px2) < 5 and abs(py1 - py2) < 5:
        print("✓ Métodos concordam! Projeção está correta.")
    else:
        print("✗ Métodos discordam! Pode haver problema na projeção.")

    # Verificar se faz sentido Leon aparecer
    if X_opt[2] > 0:
        print(f"✓ Leon está na frente da câmera (Z_opt = {X_opt[2]:.2f} > 0)")

        # Calcular ângulo de visão
        fov_horizontal = 2 * np.arctan2(w/2, K[0,0])
        fov_vertical = 2 * np.arctan2(h/2, K[1,1])

        print(f"\nCampo de visão:")
        print(f"  Horizontal: {np.degrees(fov_horizontal):.1f}°")
        print(f"  Vertical: {np.degrees(fov_vertical):.1f}°")

        # Ângulo para Leon
        angle_h = np.arctan2(X_opt[0], X_opt[2])
        angle_v = np.arctan2(X_opt[1], X_opt[2])

        print(f"\nÂngulo para Leon:")
        print(f"  Horizontal: {np.degrees(angle_h):.1f}°")
        print(f"  Vertical: {np.degrees(angle_v):.1f}°")

        if abs(angle_h) < fov_horizontal/2 and abs(angle_v) < fov_vertical/2:
            print("✓ Leon está dentro do campo de visão!")
        else:
            print("✗ Leon está fora do campo de visão!")
    else:
        print(f"✗ Leon está atrás da câmera (Z_opt = {X_opt[2]:.2f} < 0)")


if __name__ == "__main__":
    compare_projections()