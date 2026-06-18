"""
Нативные Python реализации вычислительных задач.
Алгоритмы идентичны wasm/tasks.c для честного сравнения.

Два уровня:
  PythonTasksPure  — чистый Python (интерпретатор CPython)
  PythonTasksNumPy — NumPy (обёртка над C/Fortran, для справки)

Для выводов диплома используется PythonTasksPure как основной baseline,
т.к. именно он отражает стоимость выполнения Python-кода.
NumPy-вариант показан как upper bound производительности C через Python.
"""

import math
import struct
from typing import List, Dict, Tuple


# ================================================================
#  FNV-1a хэш — ИДЕНТИЧЕН реализации в tasks.c
# ================================================================

def fnv1a_hash(data: bytes) -> int:
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


# ================================================================
#  PythonTasksPure — чистый Python (основной baseline)
# ================================================================

class PythonTasksPure:

    @staticmethod
    def filter_array(arr: List[float], threshold: float) -> List[float]:
        return [x for x in arr if x > threshold]

    @staticmethod
    def aggregate_sum(arr: List[float]) -> float:
        s = 0.0
        for x in arr:
            s += x
        return s

    @staticmethod
    def aggregate_mean(arr: List[float]) -> float:
        if not arr:
            return 0.0
        return PythonTasksPure.aggregate_sum(arr) / len(arr)

    @staticmethod
    def aggregate_min(arr: List[float]) -> float:
        if not arr:
            return 0.0
        m = arr[0]
        for x in arr[1:]:
            if x < m:
                m = x
        return m

    @staticmethod
    def aggregate_max(arr: List[float]) -> float:
        if not arr:
            return 0.0
        m = arr[0]
        for x in arr[1:]:
            if x > m:
                m = x
        return m

    @staticmethod
    def variance(arr: List[float]) -> float:
        if not arr:
            return 0.0
        mean = PythonTasksPure.aggregate_mean(arr)
        ss = 0.0
        for x in arr:
            d = x - mean
            ss += d * d
        return ss / len(arr)

    @staticmethod
    def std_dev(arr: List[float]) -> float:
        return math.sqrt(PythonTasksPure.variance(arr))

    @staticmethod
    def transform_square(arr: List[float]) -> List[float]:
        return [x * x for x in arr]

    @staticmethod
    def transform_sqrt(arr: List[float]) -> List[float]:
        return [math.sqrt(abs(x)) for x in arr]

    @staticmethod
    def transform_normalize(arr: List[float]) -> List[float]:
        if not arr:
            return []
        n = len(arr)
        mean = PythonTasksPure.aggregate_mean(arr)
        var = 0.0
        for x in arr:
            d = x - mean
            var += d * d
        var /= n
        sd = math.sqrt(var)
        if sd == 0.0:
            return [0.0] * n
        return [(x - mean) / sd for x in arr]

    @staticmethod
    def transform_map_reduce(arr: List[float]) -> float:
        s = 0.0
        for x in arr:
            s += x * x
        return s

    @staticmethod
    def cpu_hash_strings(strings: List[str]) -> List[int]:
        return [fnv1a_hash(s.encode()) for s in strings]

    @staticmethod
    def cpu_fibonacci(n: int) -> int:
        if n <= 1:
            return n
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    @staticmethod
    def cpu_prime_count(n: int) -> int:
        if n < 2:
            return 0
        sieve = bytearray(b'\x01') * (n + 1)
        sieve[0] = 0
        sieve[1] = 0
        for i in range(2, int(n ** 0.5) + 1):
            if sieve[i]:
                for j in range(i * i, n + 1, i):
                    sieve[j] = 0
        return sum(sieve)

    @staticmethod
    def cpu_matrix_multiply(a: List[float], b: List[float],
                            rows_a: int, cols_a: int, cols_b: int) -> List[float]:
        c = [0.0] * (rows_a * cols_b)
        for i in range(rows_a):
            for j in range(cols_b):
                s = 0.0
                for k in range(cols_a):
                    s += a[i * cols_a + k] * b[k * cols_b + j]
                c[i * cols_b + j] = s
        return c


# ================================================================
#  PythonTasksNumPy — NumPy (C/Fortran под капотом)
# ================================================================

try:
    import numpy as np
    _NUMPY = True
except ImportError:
    _NUMPY = False


class PythonTasksNumPy:

    @staticmethod
    def filter_array(arr, threshold: float):
        return arr[arr > threshold]

    @staticmethod
    def aggregate_sum(arr) -> float:
        return float(np.sum(arr))

    @staticmethod
    def aggregate_mean(arr) -> float:
        return float(np.mean(arr))

    @staticmethod
    def aggregate_min(arr) -> float:
        return float(np.min(arr))

    @staticmethod
    def aggregate_max(arr) -> float:
        return float(np.max(arr))

    @staticmethod
    def variance(arr) -> float:
        return float(np.var(arr))

    @staticmethod
    def std_dev(arr) -> float:
        return float(np.std(arr))

    @staticmethod
    def transform_square(arr):
        return np.square(arr)

    @staticmethod
    def transform_sqrt(arr):
        return np.sqrt(np.abs(arr))

    @staticmethod
    def transform_normalize(arr):
        m = np.mean(arr)
        s = np.std(arr)
        if s == 0:
            return np.zeros_like(arr)
        return (arr - m) / s

    @staticmethod
    def transform_map_reduce(arr) -> float:
        return float(np.sum(np.square(arr)))

    @staticmethod
    def cpu_hash_strings(strings) -> List[int]:
        return [fnv1a_hash(s.encode()) for s in strings]

    @staticmethod
    def cpu_fibonacci(n: int) -> int:
        if n <= 1:
            return n
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    @staticmethod
    def cpu_prime_count(n: int) -> int:
        if n < 2:
            return 0
        sieve = bytearray(b'\x01') * (n + 1)
        sieve[0] = 0
        sieve[1] = 0
        for i in range(2, int(n ** 0.5) + 1):
            if sieve[i]:
                for j in range(i * i, n + 1, i):
                    sieve[j] = 0
        return sum(sieve)

    @staticmethod
    def cpu_matrix_multiply(a, b):
        return np.dot(a, b)


# ================================================================
#  Реестр задач (единый источник правды)
# ================================================================

# Категории задач для формирования экспериментальных серий
TASK_CATEGORIES = {
    'filter':      ['filter'],
    'aggregate':   ['sum', 'mean', 'min', 'max'],
    'statistics':  ['variance', 'std_dev'],
    'transform':   ['square', 'map_reduce'],
    'cpu_bound':   ['fibonacci', 'prime_count'],
}

ALL_TASK_NAMES = []
for _cat_tasks in TASK_CATEGORIES.values():
    ALL_TASK_NAMES.extend(_cat_tasks)

ALL_TASK_NAMES_SET = set(ALL_TASK_NAMES)

# Типы входных данных для каждой задачи
TASK_INPUT_TYPE = {
    'filter':      'float_array',
    'sum':         'float_array',
    'mean':        'float_array',
    'min':         'float_array',
    'max':         'float_array',
    'variance':    'float_array',
    'std_dev':     'float_array',
    'square':      'float_array',
    'map_reduce':  'float_array',
    'fibonacci':   'scalar',
    'prime_count': 'scalar',
}
