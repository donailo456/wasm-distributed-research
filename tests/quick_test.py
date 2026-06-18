#!/usr/bin/env python3
"""Быстрый тест всех компонентов системы."""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

print("=" * 60)
print("БЫСТРЫЙ ТЕСТ СИСТЕМЫ")
print("=" * 60)

errors = []

# 1. Генерация данных
print("\n[1/7] Генерация данных...")
try:
    from data.generate_dataset import get_test_data
    data = get_test_data(1000, 'float')
    assert len(data) == 1000
    print("  OK")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# 2. Python Pure задачи
print("\n[2/7] Python Pure задачи...")
try:
    from native.python_tasks import PythonTasksPure, fnv1a_hash
    lst = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert abs(PythonTasksPure.aggregate_sum(lst) - 15.0) < 1e-10
    assert abs(PythonTasksPure.aggregate_mean(lst) - 3.0) < 1e-10
    assert abs(PythonTasksPure.variance(lst) - 2.0) < 1e-10
    assert PythonTasksPure.cpu_fibonacci(10) == 55
    assert PythonTasksPure.cpu_prime_count(10) == 4  # 2,3,5,7
    h = fnv1a_hash(b"hello")
    assert isinstance(h, int)
    print("  OK")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# 3. Python NumPy задачи
print("\n[3/7] Python NumPy задачи...")
try:
    from native.python_tasks import PythonTasksNumPy
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(PythonTasksNumPy.aggregate_sum(arr) - 15.0) < 1e-10
    print("  OK")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# 4. Unified runner (python_pure)
print("\n[4/7] Unified runner (python_pure)...")
try:
    from runtimes.unified_runner import create_runner
    runner = create_runner('python_pure')
    data = get_test_data(1000, 'float')
    r = runner.run('sum', data)
    assert isinstance(r, float)
    assert abs(r - data.sum()) < 1e-6
    r2 = runner.run('variance', data)
    assert isinstance(r2, float)
    print("  OK")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# 5. Metrics
print("\n[5/7] Система метрик...")
try:
    from benchmarks.metrics import (
        run_benchmark_series, compute_stats, t_test, _gc_collect
    )
    runner = create_runner('python_pure')
    data = get_test_data(10000, 'float')
    result = run_benchmark_series(
        runner=runner, task='sum', data=data,
        n_warmup=2, n_measured=5
    )
    assert result.n_iterations == 5
    assert result.exec_median_ms > 0
    assert result.result_verified
    print(f"  OK (median={result.exec_median_ms:.4f}ms)")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# 6. Wasmtime (если доступен)
print("\n[6/7] Wasmtime...")
wasm_path = ROOT / 'wasm' / 'build' / 'tasks.wasm'
try:
    from runtimes.wasmtime_runner import WasmtimeRunner
    if wasm_path.exists():
        runner = WasmtimeRunner(str(wasm_path))
        runner.initialize()
        data = get_test_data(1000, 'float')
        r = runner.aggregate_sum(data)
        expected = float(data.sum())
        assert abs(r - expected) < 1e-6, f"WASM result {r} != expected {expected}"
        print(f"  OK (sum={r:.4f})")
    else:
        print(f"  SKIP: {wasm_path} not found (run: cd wasm && ./build.sh)")
except ImportError:
    print("  SKIP: wasmtime not installed (pip install wasmtime)")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# 7. Coordinator
print("\n[7/7] Coordinator (локальный)...")
try:
    from distributed.coordinator import Coordinator
    with Coordinator(num_workers=2, use_processes=False) as coord:
        data = get_test_data(10000, 'float')
        r = coord.execute_single('sum', 'python_pure', data)
        assert r['success']
        print(f"  OK (time={r['execution_time_ms']:.4f}ms)")
except Exception as e:
    errors.append(str(e))
    print(f"  FAIL: {e}")

# Итоги
print("\n" + "=" * 60)
if errors:
    print(f"ОШИБКИ: {len(errors)}")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
    print("\nЗапуск эксперимента:")
    print(f"  cd {ROOT} && python -m benchmarks.run_benchmark --tasks sum,mean --runtimes python_pure,python_numpy")
