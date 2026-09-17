#!/usr/bin/env python3
"""
Recalcula distâncias com os valores CORRETOS de GPS
"""

import numpy as np
import pandas as pd

def calculate_distance_haversine(lat1, lon1, lat2, lon2):
    """
    Calcula distância entre dois pontos GPS
    """
    R = 6371000  # metros

    # Converter para radianos
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    # Diferenças
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    # Fórmula de Haversine
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    distance = R * c

    return distance

def main():
    print("="*70)
    print("RECÁLCULO DE DISTÂNCIAS COM VALORES CORRETOS")
    print("="*70)

    # VALORES CORRETOS DOS ARQUIVOS
    # Drone Blue (do CSV)
    drone_blue_lat = 52.6216790
    drone_blue_lon = 13.1535293

    # Drone White (vamos ler do CSV também)
    white_csv = pd.read_csv("output/white_drone_gps_complete.csv", nrows=1)
    drone_white_lat = white_csv['latitude_deg'].iloc[0]
    drone_white_lon = white_csv['longitude_deg'].iloc[0]

    # Leon GPS (primeira posição do CSV original)
    leon_lat = 52.6166969
    leon_lon = 13.1294530

    # Leon GPS (última posição - ele caminhou)
    leon_last_lat = 52.6214668
    leon_last_lon = 13.1536944

    print("\n📍 POSIÇÕES GPS CORRETAS:")
    print("-"*50)
    print(f"Drone Blue:  {drone_blue_lat:.7f}°, {drone_blue_lon:.7f}°")
    print(f"Drone White: {drone_white_lat:.7f}°, {drone_white_lon:.7f}°")
    print(f"Leon início: {leon_lat:.7f}°, {leon_lon:.7f}°")
    print(f"Leon fim:    {leon_last_lat:.7f}°, {leon_last_lon:.7f}°")

    print("\n📏 CÁLCULO DE DISTÂNCIAS:")
    print("-"*50)

    # 1. Distância entre os drones
    dist_drones = calculate_distance_haversine(
        drone_blue_lat, drone_blue_lon,
        drone_white_lat, drone_white_lon
    )
    print(f"\n1. Distância Drone Blue ↔ Drone White: {dist_drones:.1f} metros")

    # 2. Distância Drone Blue para Leon (início)
    dist_blue_leon_start = calculate_distance_haversine(
        drone_blue_lat, drone_blue_lon,
        leon_lat, leon_lon
    )
    print(f"\n2. Distância Drone Blue → Leon (início): {dist_blue_leon_start:.1f} metros")

    # 3. Distância Drone Blue para Leon (fim)
    dist_blue_leon_end = calculate_distance_haversine(
        drone_blue_lat, drone_blue_lon,
        leon_last_lat, leon_last_lon
    )
    print(f"\n3. Distância Drone Blue → Leon (fim): {dist_blue_leon_end:.1f} metros")

    # 4. Distância que Leon caminhou
    dist_leon_walked = calculate_distance_haversine(
        leon_lat, leon_lon,
        leon_last_lat, leon_last_lon
    )
    print(f"\n4. Distância que Leon caminhou: {dist_leon_walked:.1f} metros")

    # Análise mais detalhada
    print("\n" + "="*70)
    print("ANÁLISE DETALHADA")
    print("="*70)

    # Converter diferenças para metros (aproximação local)
    lat_to_meters = 111000  # 1 grau latitude ≈ 111km
    lon_to_meters = 111000 * np.cos(np.radians(drone_blue_lat))  # ajustado pela latitude

    # Diferenças em graus e metros
    dlat_drone_leon_start = drone_blue_lat - leon_lat
    dlon_drone_leon_start = drone_blue_lon - leon_lon

    dlat_drone_leon_end = drone_blue_lat - leon_last_lat
    dlon_drone_leon_end = drone_blue_lon - leon_last_lon

    print("\nDiferença Drone Blue → Leon (início):")
    print(f"  Δ Latitude:  {dlat_drone_leon_start:.7f}° = {dlat_drone_leon_start * lat_to_meters:.1f} metros (Norte)")
    print(f"  Δ Longitude: {dlon_drone_leon_start:.7f}° = {dlon_drone_leon_start * lon_to_meters:.1f} metros (Leste)")

    print("\nDiferença Drone Blue → Leon (fim):")
    print(f"  Δ Latitude:  {dlat_drone_leon_end:.7f}° = {dlat_drone_leon_end * lat_to_meters:.1f} metros (Norte)")
    print(f"  Δ Longitude: {dlon_drone_leon_end:.7f}° = {dlon_drone_leon_end * lon_to_meters:.1f} metros (Leste)")

    # Verificar no Google Maps
    print("\n" + "="*70)
    print("LINKS PARA GOOGLE MAPS")
    print("="*70)

    print("\n📍 Copie e cole no Google Maps para verificar:")
    print(f"\nDrone Blue: {drone_blue_lat}, {drone_blue_lon}")
    print(f"Drone White: {drone_white_lat}, {drone_white_lon}")
    print(f"Leon início: {leon_lat}, {leon_lon}")
    print(f"Leon fim: {leon_last_lat}, {leon_last_lon}")

    print(f"\n🔗 Link direto Drone Blue:")
    print(f"https://www.google.com/maps?q={drone_blue_lat},{drone_blue_lon}")

    print(f"\n🔗 Link direto Leon início:")
    print(f"https://www.google.com/maps?q={leon_lat},{leon_lon}")

    print(f"\n🔗 Link direto Leon fim:")
    print(f"https://www.google.com/maps?q={leon_last_lat},{leon_last_lon}")

    # Conclusão
    print("\n" + "="*70)
    print("CONCLUSÃO")
    print("="*70)

    if dist_blue_leon_end < 100:
        print("\n✅ SUCESSO! Leon terminou próximo aos drones!")
        print(f"   Distância final: apenas {dist_blue_leon_end:.1f} metros")
        print("\n   Isso indica que:")
        print("   1. Leon estava caminhando PARA o local dos drones")
        print("   2. Os dados SÃO da mesma sessão/local")
        print("   3. A projeção GPS pode funcionar!")
    else:
        print(f"\n⚠️ Leon terminou a {dist_blue_leon_end:.1f} metros dos drones")
        print("   Pode haver um pequeno desalinhamento temporal ou espacial")

if __name__ == "__main__":
    main()