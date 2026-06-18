"""
Wasmtime runtime runner.
Работает с WASM-модулем, который читает/пишет напрямую
в линейную память по переданным смещениям.
"""

import time
import math
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path

try:
    import wasmtime
    WASMTIME_AVAILABLE = True
except ImportError:
    WASMTIME_AVAILABLE = False

INPUT_OFFSET = 0


class WasmtimeRunner:
    def __init__(self, wasm_path: str):
        if not WASMTIME_AVAILABLE:
            raise RuntimeError("pip install wasmtime")
        self.wasm_path = Path(wasm_path)
        if not self.wasm_path.exists():
            raise FileNotFoundError(f"WASM file not found: {wasm_path}")
        self.engine = None
        self.store = None
        self.module = None
        self.instance = None
        self.memory = None
        self.exports: Dict[str, Any] = {}
        self._initialized = False

    def initialize(self):
        if self._initialized:
            return
        self.engine = wasmtime.Engine()
        self.store = wasmtime.Store(self.engine)
        with open(self.wasm_path, 'rb') as f:
            self.module = wasmtime.Module(self.engine, f.read())

        import_vals = []
        for imp in self.module.imports:
            if imp.module == 'env' and imp.name == 'sin':
                ft = wasmtime.FuncType([wasmtime.ValType.f64()], [wasmtime.ValType.f64()])
                import_vals.append(wasmtime.Func(self.store, ft, lambda a: [math.sin(a[0])]))
            elif imp.module == 'env' and imp.name == 'cos':
                ft = wasmtime.FuncType([wasmtime.ValType.f64()], [wasmtime.ValType.f64()])
                import_vals.append(wasmtime.Func(self.store, ft, lambda a: [math.cos(a[0])]))
            elif isinstance(imp.type, wasmtime.FuncType):
                import_vals.append(wasmtime.Func(self.store, imp.type, lambda a: [0]))

        self.instance = wasmtime.Instance(self.store, self.module, import_vals)

        exports_obj = self.instance.exports(self.store)
        for name in exports_obj:
            item = exports_obj[name]
            if isinstance(item, wasmtime.Memory):
                self.memory = item
            elif isinstance(item, wasmtime.Func):
                self.exports[name] = item

        if self.memory is None:
            raise RuntimeError("WASM module does not export memory")
        self._initialized = True

    def _call(self, name, *args):
        if name not in self.exports:
            raise RuntimeError(f"Function '{name}' not found")
        return self.exports[name](self.store, *args)

    def _write_bytes(self, data: bytes, offset: int):
        buf = self.memory.data_ptr(self.store)
        for i, b in enumerate(data):
            buf[offset + i] = b

    def _read_bytes(self, offset: int, length: int) -> bytes:
        buf = self.memory.data_ptr(self.store)
        return bytes(buf[offset:offset + length])

    def _write_array_f64(self, arr, offset):
        self._write_bytes(arr.astype(np.float64).tobytes(), offset)

    def _read_array_f64(self, offset, count):
        return np.frombuffer(self._read_bytes(offset, count * 8), dtype=np.float64).copy()

    def _output_offset(self, data):
        in_bytes = len(data) * 8
        return (in_bytes + 15) & ~15  # aligned

    # ======== Агрегация ========

    def aggregate_sum(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("aggregate_sum_f64", off, len(data)))

    def aggregate_mean(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("aggregate_mean_f64", off, len(data)))

    def aggregate_min(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("aggregate_min_f64", off, len(data)))

    def aggregate_max(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("aggregate_max_f64", off, len(data)))

    # ======== Статистика ========

    def variance(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("variance_f64", off, len(data)))

    def std_dev(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("std_dev_f64", off, len(data)))

    # ======== Трансформация ========

    def transform_square(self, data):
        self.initialize()
        in_off = INPUT_OFFSET
        out_off = self._output_offset(data)
        self._write_array_f64(data, in_off)
        self._call("transform_square_f64", in_off, len(data), out_off)
        return self._read_array_f64(out_off, len(data))

    def transform_map_reduce(self, data):
        self.initialize()
        off = INPUT_OFFSET
        self._write_array_f64(data, off)
        return float(self._call("transform_map_reduce_f64", off, len(data)))

    # ======== Фильтрация ========

    def filter_array(self, data, threshold=0.5):
        self.initialize()
        in_off = INPUT_OFFSET
        out_off = self._output_offset(data)
        self._write_array_f64(data, in_off)
        n = int(self._call("filter_array_f64", in_off, len(data), threshold, out_off))
        return self._read_array_f64(out_off, n)

    # ======== CPU-bound ========

    def fibonacci(self, n):
        self.initialize()
        return int(self._call("cpu_fibonacci", n))

    def prime_count(self, n):
        self.initialize()
        return int(self._call("cpu_prime_count", n))

    # ======== Бенчмарк ========

    def benchmark_sum(self, count):
        self.initialize()
        return float(self._call("benchmark_sum", count))

    def is_initialized(self):
        return self._initialized

    def reset(self):
        self.engine = None
        self.store = None
        self.module = None
        self.instance = None
        self.memory = None
        self.exports = {}
        self._initialized = False

    def measure_cold_start_ms(self):
        self.reset()
        t0 = time.perf_counter()
        self.initialize()
        return (time.perf_counter() - t0) * 1000.0

    def measure_data_transfer_ms(self, data):
        self.initialize()
        t0 = time.perf_counter()
        self._write_array_f64(data, INPUT_OFFSET)
        return (time.perf_counter() - t0) * 1000.0
