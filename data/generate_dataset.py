"""
Генератор наборов данных для бенчмарков.
Создаёт данные разных размеров для тестирования производительности.
"""

import numpy as np
import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple


def generate_array_data(size: int, seed: int = 42) -> np.ndarray:
    """Генерирует массив случайных чисел."""
    np.random.seed(seed)
    return np.random.randn(size).astype(np.float64)


def generate_int_array_data(size: int, min_val: int = 0, max_val: int = 1000000, seed: int = 42) -> np.ndarray:
    """Генерирует массив случайных целых чисел."""
    np.random.seed(seed)
    return np.random.randint(min_val, max_val, size=size).astype(np.int64)


def generate_string_data(size: int, string_length: int = 32, seed: int = 42) -> List[str]:
    """Генерирует массив случайных строк для CPU-bound задач."""
    np.random.seed(seed)
    chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    strings = []
    for _ in range(size):
        string = ''.join(np.random.choice(list(chars), size=string_length))
        strings.append(string)
    return strings


def save_data_binary(data: np.ndarray, filepath: str):
    """Сохраняет массив в бинарном формате."""
    data.tofile(filepath)


def save_data_json(data, filepath: str):
    """Сохраняет данные в JSON формате."""
    if isinstance(data, np.ndarray):
        data = data.tolist()
    with open(filepath, 'w') as f:
        json.dump(data, f)


def load_data_binary(filepath: str, dtype=np.float64) -> np.ndarray:
    """Загружает массив из бинарного формата."""
    return np.fromfile(filepath, dtype=dtype)


def generate_all_datasets(
    sizes: List[int],
    output_dir: str,
    formats: List[str] = ['binary', 'json']
) -> Dict[str, Dict]:
    """
    Генерирует наборы данных всех типов и размеров.
    
    Args:
        sizes: Список размеров данных
        output_dir: Директория для сохранения
        formats: Форматы сохранения
    
    Returns:
        Словарь с метаданными о созданных датасетах
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        'float_arrays': {},
        'int_arrays': {},
        'string_arrays': {}
    }
    
    print("Генерация наборов данных...")
    
    for size in sizes:
        print(f"  Размер: {size:,} элементов")
        
        # Float массивы (для агрегации, статистики)
        float_data = generate_array_data(size)
        
        # Int массивы (для фильтрации, агрегации)
        int_data = generate_int_array_data(size)
        
        # String массивы (для CPU-bound задач - хэширование)
        string_data = generate_string_data(min(size, 10000))  # Ограничиваем строки
        
        size_str = f"{size}"
        
        # Сохраняем float массивы
        if 'binary' in formats:
            filepath = output_path / f"float_array_{size}.bin"
            save_data_binary(float_data, str(filepath))
            metadata['float_arrays'][size_str] = {
                'binary': str(filepath),
                'size': size,
                'dtype': 'float64',
                'bytes': float_data.nbytes
            }
        
        if 'json' in formats:
            filepath = output_path / f"float_array_{size}.json"
            save_data_json(float_data, str(filepath))
            if size_str not in metadata['float_arrays']:
                metadata['float_arrays'][size_str] = {}
            metadata['float_arrays'][size_str]['json'] = str(filepath)
        
        # Сохраняем int массивы
        if 'binary' in formats:
            filepath = output_path / f"int_array_{size}.bin"
            save_data_binary(int_data, str(filepath))
            metadata['int_arrays'][size_str] = {
                'binary': str(filepath),
                'size': size,
                'dtype': 'int64',
                'bytes': int_data.nbytes
            }
        
        if 'json' in formats:
            filepath = output_path / f"int_array_{size}.json"
            save_data_json(int_data, str(filepath))
            if size_str not in metadata['int_arrays']:
                metadata['int_arrays'][size_str] = {}
            metadata['int_arrays'][size_str]['json'] = str(filepath)
        
        # Сохраняем string массивы
        if 'json' in formats and size <= 100000:  # JSON для строк может быть большим
            filepath = output_path / f"string_array_{size}.json"
            save_data_json(string_data, str(filepath))
            metadata['string_arrays'][size_str] = {
                'json': str(filepath),
                'size': len(string_data),
                'string_length': 32
            }
    
    # Сохраняем метаданные
    metadata_path = output_path / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nДанные сохранены в: {output_dir}")
    print(f"Метаданные: {metadata_path}")
    
    # Выводим сводку
    print("\nСгенерированные датасеты:")
    for dtype, datasets in metadata.items():
        print(f"\n  {dtype}:")
        for size, info in datasets.items():
            bytes_size = info.get('bytes', 0)
            if bytes_size > 0:
                mb = bytes_size / (1024 * 1024)
                print(f"    {size}: {mb:.2f} MB")
    
    return metadata


def get_test_data(size: int = 10000, dtype: str = 'float') -> np.ndarray:
    """
    Возвращает тестовые данные в памяти без сохранения на диск.
    
    Args:
        size: Размер массива
        dtype: Тип данных ('float', 'int', 'string')
    
    Returns:
        Массив данных
    """
    if dtype == 'float':
        return generate_array_data(size)
    elif dtype == 'int':
        return generate_int_array_data(size)
    elif dtype == 'string':
        return generate_string_data(size)
    else:
        raise ValueError(f"Unknown dtype: {dtype}")


def main():
    parser = argparse.ArgumentParser(description='Генератор данных для бенчмарков')
    parser.add_argument('--sizes', type=str, default='1000,10000,100000,1000000',
                      help='Размеры данных через запятую')
    parser.add_argument('--output', type=str, default='datasets',
                      help='Директория для сохранения')
    parser.add_argument('--formats', type=str, default='binary,json',
                      help='Форматы сохранения')
    
    args = parser.parse_args()
    
    sizes = [int(s.strip()) for s in args.sizes.split(',')]
    formats = [f.strip() for f in args.formats.split(',')]
    
    generate_all_datasets(sizes, args.output, formats)


if __name__ == '__main__':
    main()
