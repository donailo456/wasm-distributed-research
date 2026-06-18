"""
Unified runner — единый интерфейс для всех runtime.
Варианты: python_pure, python_numpy, wasmtime, wasmer.
"""

import numpy as np
from typing import Optional, Any
from pathlib import Path

from native.python_tasks import PythonTasksPure, PythonTasksNumPy, ALL_TASK_NAMES_SET

try:
    from runtimes.wasmtime_runner import WasmtimeRunner
    _WASMTIME = True
except Exception:
    WasmtimeRunner = None
    _WASMTIME = False

try:
    from runtimes.wasmer_runner import WasmerRunner
    _WASMER = True
except Exception:
    WasmerRunner = None
    _WASMER = False


RUNTIME_TYPES = ('python_pure', 'python_numpy', 'wasmtime', 'wasmer')

ARRAY_TASKS = {
    'filter', 'sum', 'mean', 'min', 'max',
    'variance', 'std_dev', 'square', 'map_reduce',
}

SCALAR_TASKS = {'fibonacci', 'prime_count'}


class UnifiedRunner:
    """Единый интерфейс для выполнения задач."""

    def __init__(self, runtime: str, wasm_path: Optional[str] = None):
        if runtime not in RUNTIME_TYPES:
            raise ValueError(f"Unknown runtime '{runtime}'. Choose: {RUNTIME_TYPES}")
        if runtime.startswith('wasm') and not wasm_path:
            raise ValueError(f"wasm_path required for runtime '{runtime}'")

        self.runtime = runtime
        self.wasm_path = wasm_path
        self._wasm = None
        self._initialized = False

    def initialize(self):
        if self._initialized:
            return
        if self.runtime == 'wasmtime':
            if not _WASMTIME:
                raise RuntimeError("pip install wasmtime")
            self._wasm = WasmtimeRunner(self.wasm_path)
            self._wasm.initialize()
        elif self.runtime == 'wasmer':
            if not _WASMER:
                raise RuntimeError("pip install wasmer wasmer-compiler-cranelift")
            self._wasm = WasmerRunner(self.wasm_path)
            self._wasm.initialize()
        self._initialized = True

    def reset(self):
        """Полный сброс — без авто-реинициализации."""
        if self._wasm:
            self._wasm.reset()
        self._wasm = None
        self._initialized = False

    # ======== Выполнение задач ========

    def run(self, task: str, data: np.ndarray, **kwargs) -> Any:
        """
        Выполнить задачу.

        Args:
            task: имя задачи (из ALL_TASK_NAMES_SET)
            data: numpy массив float64
            **kwargs: threshold для filter, n для fibonacci/prime_count
        """
        if task in ARRAY_TASKS:
            return self._run_array(task, data, **kwargs)
        elif task in SCALAR_TASKS:
            return self._run_scalar(task, **kwargs)
        else:
            raise ValueError(f"Unknown task: {task}")

    def _run_array(self, task: str, data: np.ndarray, **kwargs) -> Any:
        if self.runtime == 'python_pure':
            lst = data.tolist()
            return self._dispatch_pure(task, lst, **kwargs)
        elif self.runtime == 'python_numpy':
            return self._dispatch_numpy(task, data, **kwargs)
        else:
            self.initialize()
            return self._dispatch_wasm(task, data, **kwargs)

    def _run_scalar(self, task: str, **kwargs) -> Any:
        n = kwargs.get('n', 30)
        if self.runtime == 'python_pure':
            if task == 'fibonacci':
                return PythonTasksPure.cpu_fibonacci(n)
            elif task == 'prime_count':
                return PythonTasksPure.cpu_prime_count(n)
        elif self.runtime == 'python_numpy':
            if task == 'fibonacci':
                return PythonTasksPure.cpu_fibonacci(n)
            elif task == 'prime_count':
                return PythonTasksPure.cpu_prime_count(n)
        else:
            self.initialize()
            if task == 'fibonacci':
                return self._wasm.fibonacci(n)
            elif task == 'prime_count':
                return self._wasm.prime_count(n)
        raise ValueError(f"Unknown scalar task: {task}")

    def _dispatch_pure(self, task: str, lst: list, **kwargs) -> Any:
        T = PythonTasksPure
        dispatch = {
            'filter':     lambda: T.filter_array(lst, kwargs.get('threshold', 0.5)),
            'sum':        lambda: T.aggregate_sum(lst),
            'mean':       lambda: T.aggregate_mean(lst),
            'min':        lambda: T.aggregate_min(lst),
            'max':        lambda: T.aggregate_max(lst),
            'variance':   lambda: T.variance(lst),
            'std_dev':    lambda: T.std_dev(lst),
            'square':     lambda: T.transform_square(lst),
            'map_reduce': lambda: T.transform_map_reduce(lst),
        }
        if task not in dispatch:
            raise ValueError(f"Task '{task}' not in pure Python dispatch")
        return dispatch[task]()

    def _dispatch_numpy(self, task: str, data: np.ndarray, **kwargs) -> Any:
        T = PythonTasksNumPy
        dispatch = {
            'filter':     lambda: T.filter_array(data, kwargs.get('threshold', 0.5)),
            'sum':        lambda: T.aggregate_sum(data),
            'mean':       lambda: T.aggregate_mean(data),
            'min':        lambda: T.aggregate_min(data),
            'max':        lambda: T.aggregate_max(data),
            'variance':   lambda: T.variance(data),
            'std_dev':    lambda: T.std_dev(data),
            'square':     lambda: T.transform_square(data),
            'map_reduce': lambda: T.transform_map_reduce(data),
        }
        if task not in dispatch:
            raise ValueError(f"Task '{task}' not in NumPy dispatch")
        return dispatch[task]()

    def _dispatch_wasm(self, task: str, data: np.ndarray, **kwargs) -> Any:
        dispatch = {
            'filter':     lambda: self._wasm.filter_array(data, kwargs.get('threshold', 0.5)),
            'sum':        lambda: self._wasm.aggregate_sum(data),
            'mean':       lambda: self._wasm.aggregate_mean(data),
            'min':        lambda: self._wasm.aggregate_min(data),
            'max':        lambda: self._wasm.aggregate_max(data),
            'variance':   lambda: self._wasm.variance(data),
            'std_dev':    lambda: self._wasm.std_dev(data),
            'square':     lambda: self._wasm.transform_square(data),
            'map_reduce': lambda: self._wasm.transform_map_reduce(data),
        }
        if task not in dispatch:
            raise ValueError(f"Task '{task}' not in WASM dispatch")
        return dispatch[task]()

    # ======== Измерение накладных расходов ========

    def measure_cold_start_ms(self) -> float:
        """Измерить время холодного старта (0 для Python)."""
        if self.runtime in ('python_pure', 'python_numpy'):
            return 0.0
        self.reset()
        t0 = __import__('time').perff_counter() if False else 0
        import time
        t0 = time.perf_counter()
        self.initialize()
        return (time.perf_counter() - t0) * 1000.0

    def measure_data_transfer_ms(self, data: np.ndarray) -> float:
        """Измерить время передачи данных Python -> WASM."""
        if self.runtime in ('python_pure', 'python_numpy'):
            return 0.0
        self.initialize()
        return self._wasm.measure_data_transfer_ms(data)


def create_runner(runtime: str, wasm_path: Optional[str] = None) -> UnifiedRunner:
    return UnifiedRunner(runtime, wasm_path)
