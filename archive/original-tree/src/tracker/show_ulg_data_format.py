#!/usr/bin/env python3
"""
Mostra o formato exato dos dados no arquivo ULG
"""

from pyulog import ULog
import numpy as np
import pandas as pd

def show_ulg_data_format():
    """
    Demonstra o formato exato dos dados no arquivo ULG
    """

    print("="*80)
    print("FORMATO EXATO DOS DADOS NO ARQUIVO ULG")
    print("="*80)

    # Abrir arquivo ULG
    ulg_path = "data/multi-view-dataset/data_blue_drone/log_35_2025-12-17-15-40-50.ulg"
    ulog = ULog(ulg_path)

    # 1. Informações gerais do arquivo
    print("\n1. INFORMAÇÕES GERAIS DO ARQUIVO")
    print("-"*50)
    print(f"Tipo de arquivo: ULog (formato binário do PX4)")
    print(f"Número de datasets: {len(ulog.data_list)}")
    print(f"Duração: {(ulog.last_timestamp - ulog.start_timestamp) / 1e6:.2f} segundos")
    print(f"Start timestamp: {ulog.start_timestamp} μs")
    print(f"Last timestamp: {ulog.last_timestamp} μs")

    # 2. Listar todos os tópicos disponíveis
    print("\n2. TODOS OS TÓPICOS DISPONÍVEIS (datasets)")
    print("-"*50)
    topics = {}
    for dataset in ulog.data_list:
        if dataset.name not in topics:
            topics[dataset.name] = 0
        topics[dataset.name] += 1

    print(f"Total de tópicos únicos: {len(topics)}")
    print("\nPrimeiros 20 tópicos:")
    for i, (topic, count) in enumerate(sorted(topics.items())[:20]):
        print(f"  {i+1:2}. {topic:40} ({count} instância(s))")

    # 3. Estrutura do vehicle_global_position
    print("\n3. ESTRUTURA DETALHADA: vehicle_global_position")
    print("-"*50)

    global_pos = ulog.get_dataset('vehicle_global_position')

    print(f"Tipo do dataset: {type(global_pos)}")
    print(f"Campos disponíveis: {len(global_pos.data.keys())} campos")
    print(f"Número de amostras: {len(global_pos.data['timestamp'])}")

    print("\nCAMPOS E TIPOS DE DADOS:")
    for field_name, field_data in sorted(global_pos.data.items()):
        print(f"\n  • {field_name}:")
        print(f"    - Tipo Python: {type(field_data)}")
        print(f"    - Dtype NumPy: {field_data.dtype if isinstance(field_data, np.ndarray) else 'N/A'}")
        print(f"    - Shape: {field_data.shape if isinstance(field_data, np.ndarray) else len(field_data)}")

        # Mostrar primeiros valores
        if isinstance(field_data, np.ndarray):
            if len(field_data) > 0:
                print(f"    - Primeiros 3 valores: {field_data[:3]}")
                print(f"    - Min/Max: {np.min(field_data):.6f} / {np.max(field_data):.6f}")

    # 4. Exemplo de dados brutos
    print("\n4. EXEMPLO DE DADOS BRUTOS (primeiras 5 amostras)")
    print("-"*50)

    print("\nFormato: cada linha é uma amostra no tempo")
    print("\nTimestamp (μs) | Latitude (rad) | Longitude (rad) | Altitude (m)")
    print("-"*65)

    for i in range(min(5, len(global_pos.data['timestamp']))):
        timestamp = global_pos.data['timestamp'][i]
        lat = global_pos.data['lat'][i]
        lon = global_pos.data['lon'][i]
        alt = global_pos.data['alt'][i]

        # Mostrar em formato bruto (radianos) e convertido (graus)
        lat_deg = np.degrees(lat) if not np.isnan(lat) else 0
        lon_deg = np.degrees(lon) if not np.isnan(lon) else 0

        print(f"{timestamp:12} | {lat:+.9f} | {lon:+.9f} | {alt:7.2f}")
        print(f"{'':12} | ({lat_deg:+11.7f}°) | ({lon_deg:+11.7f}°) |")
        print()

    # 5. Estrutura do vehicle_local_position
    print("\n5. ESTRUTURA DETALHADA: vehicle_local_position")
    print("-"*50)

    local_pos = ulog.get_dataset('vehicle_local_position')

    print(f"Número de amostras: {len(local_pos.data['timestamp'])}")
    print("\nCAMPOS PRINCIPAIS:")

    important_fields = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'ax', 'ay', 'az',
                       'heading', 'xy_valid', 'z_valid', 'v_xy_valid', 'v_z_valid']

    for field in important_fields:
        if field in local_pos.data:
            data = local_pos.data[field]
            if isinstance(data, np.ndarray) and len(data) > 0:
                print(f"  • {field:12}: tipo={data.dtype}, shape={data.shape}, exemplo={data[0]:.3f}")

    # 6. Estrutura do vehicle_attitude
    print("\n6. ESTRUTURA DETALHADA: vehicle_attitude")
    print("-"*50)

    attitude = ulog.get_dataset('vehicle_attitude')

    print(f"Número de amostras: {len(attitude.data['timestamp'])}")
    print("\nQUATERNION (orientação):")

    # Quaternion fields
    q_fields = ['q[0]', 'q[1]', 'q[2]', 'q[3]']
    print("  Formato: [w, x, y, z] (quaternion)")

    for i in range(min(3, len(attitude.data['timestamp']))):
        q_values = [attitude.data[field][i] for field in q_fields if field in attitude.data]
        if len(q_values) == 4:
            print(f"  Amostra {i}: [{q_values[0]:+.4f}, {q_values[1]:+.4f}, {q_values[2]:+.4f}, {q_values[3]:+.4f}]")

    # 7. Taxas de amostragem
    print("\n7. TAXAS DE AMOSTRAGEM DOS PRINCIPAIS TÓPICOS")
    print("-"*50)

    topics_to_check = ['vehicle_global_position', 'vehicle_local_position', 'vehicle_attitude']

    for topic_name in topics_to_check:
        dataset = ulog.get_dataset(topic_name)
        timestamps = dataset.data['timestamp']

        if len(timestamps) > 1:
            # Calcular taxa de amostragem média
            dt = np.diff(timestamps) / 1e6  # Converter para segundos
            avg_rate = 1.0 / np.mean(dt)

            print(f"\n  {topic_name}:")
            print(f"    - Amostras: {len(timestamps)}")
            print(f"    - Taxa média: {avg_rate:.1f} Hz")
            print(f"    - Período médio: {np.mean(dt)*1000:.1f} ms")

    # 8. Formato de timestamp
    print("\n8. FORMATO DOS TIMESTAMPS")
    print("-"*50)

    print("Timestamps são em MICROSEGUNDOS (μs) desde o boot do sistema")
    print("Para converter para segundos: timestamp / 1_000_000")
    print("Para converter para nanosegundos: timestamp * 1_000")

    example_ts = global_pos.data['timestamp'][0]
    print(f"\nExemplo:")
    print(f"  Valor bruto: {example_ts} μs")
    print(f"  Em segundos: {example_ts/1e6:.3f} s")
    print(f"  Em milissegundos: {example_ts/1e3:.1f} ms")
    print(f"  Em nanosegundos: {example_ts*1e3:.0f} ns")

    # 9. Mostrar estrutura completa de um dataset
    print("\n9. ESTRUTURA COMPLETA DE vehicle_global_position")
    print("-"*50)
    print("TODOS os campos disponíveis:")

    for field_name in sorted(global_pos.data.keys()):
        field_data = global_pos.data[field_name]
        if isinstance(field_data, np.ndarray):
            print(f"  {field_name:25} → numpy.ndarray, dtype={field_data.dtype}, shape={field_data.shape}")
        else:
            print(f"  {field_name:25} → {type(field_data)}")

    # 10. Valores GPS específicos
    print("\n10. DADOS GPS DETALHADOS (FORMATO EXATO)")
    print("-"*50)

    print("ATENÇÃO: Os valores de latitude/longitude vêm em RADIANOS!")
    print("Conversão: graus = radianos × (180/π)")

    lat_rad = global_pos.data['lat'][0]
    lon_rad = global_pos.data['lon'][0]
    alt_m = global_pos.data['alt'][0]

    print(f"\nPrimeira posição GPS:")
    print(f"  Latitude:")
    print(f"    - Valor bruto (radianos): {lat_rad:.10f}")
    print(f"    - Valor em graus: {np.degrees(lat_rad):.8f}°")
    print(f"  Longitude:")
    print(f"    - Valor bruto (radianos): {lon_rad:.10f}")
    print(f"    - Valor em graus: {np.degrees(lon_rad):.8f}°")
    print(f"  Altitude:")
    print(f"    - Valor (metros): {alt_m:.2f} m")

    # Verificar se há outros campos GPS
    gps_fields = [f for f in global_pos.data.keys() if 'lat' in f.lower() or 'lon' in f.lower()]
    print(f"\nTodos os campos relacionados a GPS:")
    for field in sorted(gps_fields):
        print(f"  - {field}")

if __name__ == "__main__":
    show_ulg_data_format()