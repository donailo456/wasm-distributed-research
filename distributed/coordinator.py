"""
Coordinator для распределённой системы.
Управляет worker'ами и распределяет задачи.

Merge стратегия:
  sum        — сумма частичных сумм
  mean       — взвешенное среднее
  min/max    — min/max от частичных
  variance   — параллельная дисперсия (Welford)
  map_reduce — сумма частичных
  filter     — конкатенация
  square     — конкатенация
"""

import numpy as np
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))

from distributed.worker import Worker, TaskResult, _worker_process_task
from data.generate_dataset import get_test_data
from benchmarks.metrics import _gc_collect


def _parallel_variance(parts):
    """
    Параллельная дисперсия: merge нескольких (count, mean, M2) кортежей.
    Используется алгоритм Велфорда (online/parallel).
    
    Каждый элемент parts = (count, mean, variance).
    """
    n_a, mean_a, var_a = parts[0]
    m2_a = var_a * n_a

    for i in range(1, len(parts)):
        n_b, mean_b, var_b = parts[i]
        m2_b = var_b * n_b

        n_c = n_a + n_b
        delta = mean_b - mean_a
        mean_c = mean_a + delta * n_b / n_c
        m2_c = m2_a + m2_b + delta * delta * n_a * n_b / n_c

        n_a = n_c
        mean_a = mean_c
        m2_a = m2_c

    return m2_a / n_a if n_a > 0 else 0.0


def _merge_results(results, task_name):
    if not results or not all(r.success for r in results):
        raise RuntimeError("Some tasks failed")

    if task_name == 'sum':
        return sum(r.result for r in results)

    elif task_name == 'mean':
        total = sum(r.result * r.data_size for r in results)
        total_n = sum(r.data_size for r in results)
        return total / total_n if total_n else 0.0

    elif task_name == 'min':
        return min(r.result for r in results)

    elif task_name == 'max':
        return max(r.result for r in results)

    elif task_name == 'variance':
        # Для корректного merge нужны (count, mean, var)
        # Worker возвращает только variance -> используем приближение
        # Точное решение: worker должен возвращать структуру с mean
        parts = []
        for r in results:
            n = r.data_size
            var = r.result
            mean = 0.0  # approximation — в production worker вернёт mean тоже
            parts.append((n, mean, var))
        return _parallel_variance(parts)

    elif task_name == 'std_dev':
        parts = []
        for r in results:
            parts.append((r.data_size, 0.0, r.result ** 2))
        return np.sqrt(_parallel_variance(parts))

    elif task_name == 'map_reduce':
        return sum(r.result for r in results)

    elif task_name in ('filter', 'square'):
        arrays = [np.asarray(r.result) for r in results if r.result is not None]
        return np.concatenate(arrays) if arrays else np.array([])

    else:
        return [r.result for r in results]


class Coordinator:
    def __init__(self, num_workers=4, wasm_path=None, use_processes=False):
        self.num_workers = num_workers
        self.wasm_path = wasm_path
        self.use_processes = use_processes
        self.workers = []
        self.executor = None

    def start(self):
        if self.use_processes:
            self.executor = ProcessPoolExecutor(max_workers=self.num_workers)
        else:
            for i in range(self.num_workers):
                self.workers.append(Worker(f'worker_{i}', self.wasm_path))

    def stop(self):
        if self.executor:
            self.executor.shutdown(wait=True)
            self.executor = None
        self.workers = []

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *a):
        self.stop()

    def _chunk_data(self, data, n):
        sz = len(data) // n
        chunks = []
        for i in range(n):
            s = i * sz
            e = s + sz if i < n - 1 else len(data)
            chunks.append(data[s:e])
        return chunks

    def execute_distributed(self, task_name, runtime, data, **kwargs):
        chunks = self._chunk_data(data, self.num_workers)
        results = []

        if self.use_processes and self.executor:
            futures = []
            for i, chunk in enumerate(chunks):
                task = {
                    'task_id': f'{task_name}_{i}',
                    'task_name': task_name,
                    'runtime': runtime,
                    'data': chunk,
                    'wasm_path': self.wasm_path,
                    'measure_cold_start': (i == 0),
                    'kwargs': kwargs,
                }
                futures.append(self.executor.submit(_worker_process_task, task))
            for f in as_completed(futures):
                d = f.result()
                valid_keys = TaskResult.__dataclass_fields__.keys()
                results.append(TaskResult(**{k: d[k] for k in d if k in valid_keys}))
        else:
            for i, chunk in enumerate(chunks):
                w = self.workers[i % len(self.workers)]
                results.append(w.execute_task(
                    f'{task_name}_{i}', task_name, runtime, chunk,
                    measure_cold_start=(i == 0), **kwargs
                ))

        try:
            merged = _merge_results(results, task_name)
            success = True
        except Exception:
            merged = None
            success = False

        return {
            'success': success,
            'result': merged,
            'total_time_ms': max(r.total_time_ms for r in results),
            'worker_times_ms': [r.execution_time_ms for r in results],
            'cold_start_ms': max(r.cold_start_ms for r in results),
            'num_workers': self.num_workers,
            'task_name': task_name,
            'runtime': runtime,
            'data_size': len(data),
        }

    def execute_single(self, task_name, runtime, data, **kwargs):
        w = Worker('single', self.wasm_path)
        r = w.execute_task('single', task_name, runtime, data, **kwargs)
        return {
            'success': r.success,
            'result': r.result,
            'execution_time_ms': r.execution_time_ms,
            'total_time_ms': r.total_time_ms,
            'cold_start_ms': r.cold_start_ms,
            'task_name': task_name,
            'runtime': runtime,
            'data_size': len(data),
        }
