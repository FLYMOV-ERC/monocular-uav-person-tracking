#!/usr/bin/env python3
"""
Corrige os parâmetros da câmera para a resolução correta
"""

import numpy as np


def scale_camera_params(fx_orig, fy_orig, cx_orig, cy_orig,
                        width_orig, height_orig,
                        width_new, height_new):
    """
    Escala parâmetros da câmera para nova resolução
    """

    # Fator de escala
    scale_x = width_new / width_orig
    scale_y = height_new / height_orig

    # Escalar parâmetros
    fx_new = fx_orig * scale_x
    fy_new = fy_orig * scale_y
    cx_new = cx_orig * scale_x
    cy_new = cy_orig * scale_y

    return fx_new, fy_new, cx_new, cy_new


def main():
    print("="*70)
    print("CORREÇÃO DOS PARÂMETROS DA CÂMERA")
    print("="*70)

    # Parâmetros originais (para 1280x960)
    width_orig = 1280
    height_orig = 960
    fx_orig = 1592.257037
    fy_orig = 1513.221924
    cx_orig = 640.451350
    cy_orig = 434.127426

    print("\n1. PARÂMETROS ORIGINAIS (1280x960):")
    print("-"*50)
    print(f"fx = {fx_orig:.2f}")
    print(f"fy = {fy_orig:.2f}")
    print(f"cx = {cx_orig:.2f}")
    print(f"cy = {cy_orig:.2f}")

    # Nova resolução
    width_new = 640
    height_new = 480

    # Calcular novos parâmetros
    fx_new, fy_new, cx_new, cy_new = scale_camera_params(
        fx_orig, fy_orig, cx_orig, cy_orig,
        width_orig, height_orig,
        width_new, height_new
    )

    print(f"\n2. PARÂMETROS CORRIGIDOS ({width_new}x{height_new}):")
    print("-"*50)
    print(f"fx = {fx_new:.2f}")
    print(f"fy = {fy_new:.2f}")
    print(f"cx = {cx_new:.2f}")
    print(f"cy = {cy_new:.2f}")

    # Verificar campo de visão
    fov_h_orig = 2 * np.degrees(np.arctan2(width_orig/2, fx_orig))
    fov_v_orig = 2 * np.degrees(np.arctan2(height_orig/2, fy_orig))

    fov_h_new = 2 * np.degrees(np.arctan2(width_new/2, fx_new))
    fov_v_new = 2 * np.degrees(np.arctan2(height_new/2, fy_new))

    print("\n3. CAMPO DE VISÃO:")
    print("-"*50)
    print(f"Original (1280x960):")
    print(f"  Horizontal: {fov_h_orig:.1f}°")
    print(f"  Vertical: {fov_v_orig:.1f}°")

    print(f"\nCorrigido (640x480):")
    print(f"  Horizontal: {fov_h_new:.1f}°")
    print(f"  Vertical: {fov_v_new:.1f}°")

    print("\n4. CÓDIGO PARA USAR:")
    print("-"*50)
    print("def get_corrected_params():")
    print("    params = Params()")
    print("    # ... outros parâmetros ...")
    print("    ")
    print("    # Parâmetros corrigidos para 640x480")
    print(f"    params.image_width = {width_new}")
    print(f"    params.image_height = {height_new}")
    print(f"    params.fx = {fx_new:.6f}")
    print(f"    params.fy = {fy_new:.6f}")
    print(f"    params.cx = {cx_new:.6f}")
    print(f"    params.cy = {cy_new:.6f}")
    print("    ")
    print("    # Distortion coefficients (mantém os mesmos)")
    print("    params.dist_coeffs = np.array([-0.494101, 0.262606, 0.000923, -0.002056, 0.000000])")
    print("    ")
    print("    return params")

    print("\n✅ CONCLUSÃO:")
    print("-"*50)
    print("O problema era que estávamos usando parâmetros de calibração")
    print("para imagem 1280x960 em um vídeo 640x480!")
    print("Com os parâmetros corrigidos, o FOV será ~45° (normal)")
    print("ao invés de 22.7° (muito estreito).")


if __name__ == "__main__":
    main()