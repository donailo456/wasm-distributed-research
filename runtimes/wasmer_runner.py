"""
Wasmer runtime runner.
Правильная работа с экспортированной WASM-памятью.
"""

import time
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path

try:
    from wasmer import Store, Module, Instance, Memory
    from wasmer_compiler_cranelift import Compiler
    from wasmer import engine as wasmer_engine
    WASMER_AVAILABLE = True
except ImportError:
    WASMER_AVAILABLE = False


class WasmerRunner:
    def __init__(self, wasm_path: str):
        if not WASMER_AVAILABLE:
            raise RuntimeError("pip install wasmer wasmer-compiler-cranelift")

        self.wasm_path = Path(wasm_path)
        if not self.wasm_path.exists():
            raise FileNotFoundError(f"WASM file not found: {wasm_path}")

        self.store = None
        self.module = None
        self.instance = None
        self.memory = None
        self.exports: Dict[str, Any] = {}
        self._initialized = False

    def initialize(self):
        if self._initialized:
            return

        self.store = Store(wasmer_engine.JIT(Compiler))

        with open(self.wasm_path, 'rb') as f:
            wasm_bytes = f.read()

        self.module = Module(self.store, wasm_bytes)

        # Модуль НЕ импортирует память
        import_obj = {}
        self.instance = Instance(self.module, import_obj)

        # Собираем экспорты
        for name in dir(self.instance.exports):
            if name.startswith('_'):
                continue
            try:
                attr = getattr(self.instance.exports, name)
                if isinstance(attr, Memory):
                    self.memory = attr
                elif callable(attr):
                    self.exports[name] = attr
            except Exception:
                continue

        if self.memory is None:
            raise RuntimeError("WASM module does not export memory")

        self._initialized = True

    def _call(self, name: str, *args):
        if name not in self.exports:
            raise RuntimeError(f"Function '{name}' not found in WASM exports")
        return self.exports[name](*args)

    def _write_bytes(self, data: bytes, offset: int):
        view = memoryview(self.memory.buffer)
        view[offset:offset + len(data)] = data

    def _read_bytes(self, offset: int, length: int) -> bytes:
        view = memoryview(self.memory.buffer)
        return bytes(view[offset:offset + length])

    def _write_array_f64(self, arr: np.ndarray, offset: int):
        self._write_bytes(arr.astype(np.float64).tobytes(), offset)

    def _write_array_i64(self, arr: np.ndarray, offset: int):
        self._write_bytes(arr.astype(np.int64).tobytes(), offset)

    def _read_array_f64(self, offset: int, count: int) -> np.ndarray:
        raw = self._read_bytes(offset, count * 8)
        return np.frombuffer(raw, dtype=np.float64).copy()

    def _data_offset(self) -> int:
        return int(self._call("get_data_offset"))

    def _output_offset(self, input_bytes: int) -> int:
        return int(self._call("get_output_offset", input_bytes))

    # ======== Агрегация ========

    def aggregate_sum(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("aggregate_sum_f64", off, len(data)))

    def aggregate_mean(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("aggregate_mean_f64", off, len(data)))

    def aggregate_min(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("aggregate_min_f64", off, len(data)))

    def aggregate_max(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("aggregate_max_f64", off, len(data)))

    # ======== Статистика ========

    def variance(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("variance_f64", off, len(data)))

    def std_dev(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("std_dev_f64", off, len(data)))

    # ======== Трансформация ========

    def transform_square(self, data: np.ndarray) -> np.ndarray:
        self.initialize()
        in_off = self._data_offset()
        out_off = self._output_offset(len(data) * 8)
        self._write_array_f64(data, in_off)
        self._call("transform_square_f64", in_off, len(data), out_off)
        return self._read_array_f64(out_off, len(data))

    def transform_map_reduce(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        self._write_array_f64(data, off)
        return float(self._call("transform_map_reduce_f64", off, len(data)))

    # ======== Фильтрация ========

    def filter_array(self, data: np.ndarray, threshold: float) -> np.ndarray:
        self.initialize()
        in_off = self._data_offset()
        out_off = self._output_offset(len(data) * 8)
        self._write_array_f64(data, in_off)
        n = int(self._call("filter_array_f64", in_off, len(data), threshold, out_off))
        return self._read_array_f64(out_off, n)

    # ======== CPU-bound ========

    def fibonacci(self, n: int) -> int:
        self.initialize()
        return int(self._call("cpu_fibonacci", n))

    def prime_count(self, n: int) -> int:
        self.initialize()
        return int(self._call("cpu_prime_count", n))

    # ======== Бенчмарк ========

    def benchmark_sum(self, count: int) -> float:
        self.initialize()
        return float(self._call("benchmark_sum", count))

    def is_initialized(self) -> bool:
        return self._initialized

    def reset(self):
        self.store = None
        self.module = None
        self.instance = None
        self.memory = None
        self.exports = {}
        self._initialized = False

    def measure_cold_start_ms(self) -> float:
        self.reset()
        t0 = time.perf_counter()
        self.initialize()
        return (time.perf_counter() - t0) * 1000.0

    def measure_data_transfer_ms(self, data: np.ndarray) -> float:
        self.initialize()
        off = self._data_offset()
        t0 = time.perf_counter()
        self._write_array_f64(data, off)
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0
