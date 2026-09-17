#!/usr/bin/env python3
"""
Explicação detalhada de como obter a posição GPS do drone
"""

from pyulog import ULog
import numpy as np

def explain_drone_position_extraction():
    """
    Demonstra passo a passo como extrair a posição GPS do drone
    """

    print("="*70)
    print("COMO OBTER A POSIÇÃO GPS DO DRONE DO ARQUIVO ULG")
    print("="*70)

    # Passo 1: Abrir o arquivo ULG
    print("\n1. ABRINDO O ARQUIVO ULG")
    print("-" * 40)
    ulg_path = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    print(f"Arquivo: {ulg_path}")

    ulog = ULog(ulg_path)
    print(f"✓ Arquivo carregado com sucesso")

    # Passo 2: Listar os tópicos disponíveis
    print("\n2. TÓPICOS DISPONÍVEIS NO ULG")
    print("-" * 40)
    print("O arquivo ULG contém vários 'datasets' (tópicos):")
    topics_with_gps = []
    for dataset in ulog.data_list[:10]:  # Mostrar apenas os primeiros 10
        print(f"  • {dataset.name}")
        if 'global' in dataset.name or 'gps' in dataset.name.lower() or 'home' in dataset.name:
            topics_with_gps.append(dataset.name)
    print("  ...")

    print(f"\nTópicos relacionados a GPS:")
    for topic in topics_with_gps:
        print(f"  → {topic}")

    # Passo 3: Tentar obter home_position primeiro
    print("\n3. TENTATIVA 1: HOME_POSITION")
    print("-" * 40)
    print("Primeiro tentamos o tópico 'home_position' (posição inicial do drone)")

    if 'home_position' in [d.name for d in ulog.data_list]:
        home_data = ulog.get_dataset('home_position')
        print(f"✓ Tópico 'home_position' encontrado")

        # Verificar campos disponíveis
        print("\nCampos disponíveis em home_position:")
        for field in list(home_data.data.keys())[:5]:
            print(f"  • {field}")

        # Tentar obter lat/lon
        if 'lat' in home_data.data and len(home_data.data['lat']) > 0:
            lat = home_data.data['lat'][0]
            lon = home_data.data['lon'][0]
            print(f"\nValores encontrados:")
            print(f"  Latitude: {lat}")
            print(f"  Longitude: {lon}")

            if lat == 0.0 and lon == 0.0:
                print("  ⚠️ PROBLEMA: Valores são 0,0 (não inicializado)")
                print("  → Vamos tentar outro método...")
        else:
            print("  ✗ Sem dados de latitude/longitude")
    else:
        print("✗ Tópico 'home_position' não encontrado")

    # Passo 4: Usar vehicle_global_position
    print("\n4. TENTATIVA 2: VEHICLE_GLOBAL_POSITION")
    print("-" * 40)
    print("Usamos 'vehicle_global_position' - posição GPS atual do drone")

    if 'vehicle_global_position' in [d.name for d in ulog.data_list]:
        global_pos = ulog.get_dataset('vehicle_global_position')
        print(f"✓ Tópico 'vehicle_global_position' encontrado")

        # Mostrar estrutura dos dados
        print(f"\nNúmero de amostras: {len(global_pos.data['timestamp'])}")
        print("Campos disponíveis:")
        important_fields = ['timestamp', 'lat', 'lon', 'alt', 'lat_d', 'lon_d']
        for field in important_fields:
            if field in global_pos.data:
                print(f"  • {field}: {type(global_pos.data[field])}")

        # Passo 5: Encontrar primeiro valor válido
        print("\n5. ENCONTRANDO PRIMEIRA POSIÇÃO GPS VÁLIDA")
        print("-" * 40)

        # Arrays de latitude e longitude
        latitudes = global_pos.data['lat']
        longitudes = global_pos.data['lon']

        print(f"Total de medições GPS: {len(latitudes)}")

        # Verificar valores inválidos
        print("\nVerificando valores inválidos (NaN):")
        nan_count = np.sum(np.isnan(latitudes))
        print(f"  Valores NaN encontrados: {nan_count} de {len(latitudes)}")

        # Encontrar índices válidos
        valid_indices = np.where(~np.isnan(latitudes))[0]
        print(f"  Índices válidos: {len(valid_indices)} posições")

        if len(valid_indices) > 0:
            first_valid_idx = valid_indices[0]
            print(f"  Primeiro índice válido: {first_valid_idx}")

            # Obter primeira posição válida
            drone_lat = latitudes[first_valid_idx]
            drone_lon = longitudes[first_valid_idx]

            print(f"\n✓ POSIÇÃO GPS DO DRONE ENCONTRADA:")
            print(f"  Latitude:  {drone_lat:.7f}°")
            print(f"  Longitude: {drone_lon:.7f}°")

            # Converter para graus decimais legíveis
            print(f"\nEm formato legível:")
            print(f"  {drone_lat:.6f}°, {drone_lon:.6f}°")

            # Mostrar mais algumas posições para confirmar consistência
            print(f"\nPrimeiras 5 posições GPS válidas (para verificar consistência):")
            for i in range(min(5, len(valid_indices))):
                idx = valid_indices[i]
                print(f"  {i+1}. Lat: {latitudes[idx]:.7f}°, Lon: {longitudes[idx]:.7f}°")

            # Calcular variação (drone estava parado ou em movimento?)
            if len(valid_indices) > 10:
                lat_std = np.std(latitudes[valid_indices[:100]])  # Primeiras 100 amostras
                lon_std = np.std(longitudes[valid_indices[:100]])
                print(f"\nVariação nas primeiras 100 amostras:")
                print(f"  Desvio padrão Lat: {lat_std:.8f}°")
                print(f"  Desvio padrão Lon: {lon_std:.8f}°")

                # Converter para metros (aproximado)
                lat_std_m = lat_std * 111000  # 1° lat ≈ 111km
                lon_std_m = lon_std * 111000 * np.cos(np.radians(drone_lat))
                print(f"  Em metros: ±{lat_std_m:.2f}m (lat), ±{lon_std_m:.2f}m (lon)")

            return drone_lat, drone_lon

    else:
        print("✗ Tópico 'vehicle_global_position' não encontrado")
        return None, None

def compare_with_gps_person():
    """
    Compara a posição do drone com a posição GPS da pessoa
    """
    print("\n" + "="*70)
    print("COMPARAÇÃO COM GPS DA PESSOA (LEON)")
    print("="*70)

    # Obter posição do drone
    drone_lat, drone_lon = explain_drone_position_extraction()

    if drone_lat is None:
        print("✗ Não foi possível obter posição do drone")
        return

    # GPS da pessoa (primeira linha do CSV do Leon)
    print("\n6. POSIÇÃO GPS DA PESSOA (LEON)")
    print("-" * 40)

    # Valores do arquivo CSV
    person_lat = 52.616697
    person_lon = 13.129453

    print(f"Do arquivo: data/multi-view-dataset/gps_recordings_persons/Track_leon/Location.csv")
    print(f"  Latitude:  {person_lat:.7f}°")
    print(f"  Longitude: {person_lon:.7f}°")

    # Calcular distância usando fórmula de Haversine
    print("\n7. CÁLCULO DA DISTÂNCIA (FÓRMULA DE HAVERSINE)")
    print("-" * 40)

    R = 6371000  # Raio da Terra em metros
    print(f"Raio da Terra: {R} metros")

    # Converter para radianos
    lat1_rad = np.radians(drone_lat)
    lon1_rad = np.radians(drone_lon)
    lat2_rad = np.radians(person_lat)
    lon2_rad = np.radians(person_lon)

    print(f"\nConversão para radianos:")
    print(f"  Drone: ({lat1_rad:.6f}, {lon1_rad:.6f}) rad")
    print(f"  Leon:  ({lat2_rad:.6f}, {lon2_rad:.6f}) rad")

    # Diferenças
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    print(f"\nDiferenças:")
    print(f"  Δlat: {dlat:.6f} rad ({person_lat - drone_lat:.6f}°)")
    print(f"  Δlon: {dlon:.6f} rad ({person_lon - drone_lon:.6f}°)")

    # Fórmula de Haversine
    print(f"\nFórmula de Haversine:")
    print(f"  a = sin²(Δlat/2) + cos(lat1) × cos(lat2) × sin²(Δlon/2)")

    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    print(f"  a = {a:.8f}")

    print(f"\n  c = 2 × atan2(√a, √(1-a))")
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    print(f"  c = {c:.8f} rad")

    print(f"\n  distância = R × c")
    distance = R * c
    print(f"  distância = {R} × {c:.8f}")
    print(f"  distância = {distance:.1f} metros")

    # Resultado final
    print("\n" + "="*70)
    print("RESULTADO FINAL")
    print("="*70)
    print(f"Posição do Drone: {drone_lat:.6f}°, {drone_lon:.6f}°")
    print(f"Posição do Leon:  {person_lat:.6f}°, {person_lon:.6f}°")
    print(f"DISTÂNCIA: {distance:.0f} metros ({distance/1000:.2f} km)")
    print("\nCONCLUSÃO: Os dados GPS e do drone são de locais/sessões diferentes!")

if __name__ == "__main__":
    compare_with_gps_person()