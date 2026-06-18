"""
Система сбора метрик для бенчмарков.
Научная корректность: GC control, раздельные cold/warm измерения,
статистическая значимость, outlier removal.
"""

import gc
import os
import time
import math
import numpy as np
import psutil
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from scipy import stats as scipy_stats


@dataclass
class SingleRunResult:
    """Результат одного прогона задачи."""
    task: str = ""
    runtime: str = ""
    data_size: int = 0
    iteration: int = 0

    cold_start_ms: float = 0.0
    data_transfer_ms: float = 0.0
    execution_ms: float = 0.0
    total_ms: float = 0.0

    result_value: Any = None
    result_verified: bool = True


@dataclass
class BenchmarkResult:
    """Агрегированный результат серии прогонов."""
    task: str = ""
    runtime: str = ""
    data_size: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    n_iterations: int = 0
    n_warmup: int = 0

    cold_start_ms: float = 0.0
    data_transfer_ms: float = 0.0

    # Статистики execution_ms (только warm прогоны)
    exec_mean_ms: float = 0.0
    exec_median_ms: float = 0.0
    exec_std_ms: float = 0.0
    exec_min_ms: float = 0.0
    exec_max_ms: float = 0.0
    exec_p95_ms: float = 0.0
    exec_p99_ms: float = 0.0
    exec_all_ms: List[float] = field(default_factory=list)

    memory_rss_before_mb: float = 0.0
    memory_rss_after_mb: float = 0.0
    memory_delta_mb: float = 0.0

    result_verified: bool = True
    reference_value: Any = None

    def to_csv_row(self) -> Dict[str, Any]:
        d = {
            'task': self.task,
            'runtime': self.runtime,
            'data_size': self.data_size,
            'timestamp': self.timestamp,
            'n_iterations': self.n_iterations,
            'cold_start_ms': self.cold_start_ms,
            'data_transfer_ms': self.data_transfer_ms,
            'exec_mean_ms': self.exec_mean_ms,
            'exec_median_ms': self.exec_median_ms,
            'exec_std_ms': self.exec_std_ms,
            'exec_min_ms': self.exec_min_ms,
            'exec_max_ms': self.exec_max_ms,
            'exec_p95_ms': self.exec_p95_ms,
            'exec_p99_ms': self.exec_p99_ms,
            'memory_rss_before_mb': self.memory_rss_before_mb,
            'memory_rss_after_mb': self.memory_rss_after_mb,
            'memory_delta_mb': self.memory_delta_mb,
            'result_verified': self.result_verified,
        }
        return d


def _gc_collect():
    """Принудительный сбор мусора перед измерением."""
    gc.collect()
    gc.collect()
    gc.collect()


def _get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _remove_outliers_iqr(values: List[float], factor: float = 1.5) -> List[float]:
    """Удаление выбросов методом IQR."""
    if len(values) < 4:
        return list(values)
    arr = np.array(values)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    lo = q1 - factor * iqr
    hi = q3 + factor * iqr
    return [float(v) for v in arr if lo <= v <= hi]


def compute_stats(values: List[float]) -> Dict[str, float]:
    """Полная статистика по списку значений."""
    if not values:
        return {}
    arr = np.array(values)
    return {
        'mean': float(np.mean(arr)),
        'median': float(np.median(arr)),
        'std': float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'n': len(arr),
    }


def t_test(sample_a: List[float], sample_b: List[float]) -> Dict[str, float]:
    """
    Welch's t-test: проверка статистической значимости разницы.
    H0: средние равны.
    """
    if len(sample_a) < 2 or len(sample_b) < 2:
        return {'t_stat': 0.0, 'p_value': 1.0, 'significant_005': False}
    t_stat, p_value = scipy_stats.ttest_ind(sample_a, sample_b, equal_var=False)
    return {
        't_stat': float(t_stat),
        'p_value': float(p_value),
        'significant_005': p_value < 0.05,
        'significant_001': p_value < 0.01,
    }


def mann_whitney_u(sample_a: List[float], sample_b: List[float]) -> Dict[str, float]:
    """Mann-Whitney U test (непараметрический)."""
    if len(sample_a) < 2 or len(sample_b) < 2:
        return {'u_stat': 0.0, 'p_value': 1.0, 'significant_005': False}
    u_stat, p_value = scipy_stats.mannwhitneyu(sample_a, sample_b, alternative='two-sided')
    return {
        'u_stat': float(u_stat),
        'p_value': float(p_value),
        'significant_005': p_value < 0.05,
    }


def run_benchmark_series(
    runner,          # UnifiedRunner
    task: str,
    data: np.ndarray,
    n_warmup: int = 10,
    n_measured: int = 30,
    measure_cold_start: bool = True,
    measure_data_transfer: bool = True,
    verify_against: Any = None,
    **kwargs
) -> BenchmarkResult:
    """
    Провести серию прогонов с полной научной методологией.

    1. GC collect
    2. Warmup прогоны (не измеряются)
    3. Cold start (1 измерение, отдельная метрика)
    4. N warm прогонов (основные данные)
    5. IQR outlier removal
    6. Статистики: mean, median, std, p95, p99
    7. Верификация результата
    """
    result = BenchmarkResult(
        task=task,
        runtime=runner.runtime,
        data_size=len(data),
        n_warmup=n_warmup,
    )

    _gc_collect()
    result.memory_rss_before_mb = _get_rss_mb()

    # -- Cold start --
    if measure_cold_start and runner.runtime.startswith('wasm'):
        result.cold_start_ms = runner.measure_cold_start_ms()
    else:
        result.cold_start_ms = 0.0
        runner.initialize()

    # -- Data transfer --
    if measure_data_transfer and runner.runtime.startswith('wasm'):
        result.data_transfer_ms = runner.measure_data_transfer_ms(data)

    # -- Warmup --
    for _ in range(n_warmup):
        try:
            runner.run(task, data, **kwargs)
        except Exception:
            pass

    # -- Измеряемые прогоны --
    warm_times = []
    reference_val = None

    for i in range(n_measured):
        _gc_collect()
        t0 = time.perf_counter()
        val = runner.run(task, data, **kwargs)
        t1 = time.perf_counter()
        dt = (t1 - t0) * 1000.0
        warm_times.append(dt)

        if i == 0:
            reference_val = val

    # -- Outlier removal --
    clean_times = _remove_outliers_iqr(warm_times)
    if not clean_times:
        clean_times = warm_times

    result.exec_all_ms = warm_times
    result.n_iterations = len(warm_times)

    st = compute_stats(clean_times)
    result.exec_mean_ms = st.get('mean', 0)
    result.exec_median_ms = st.get('median', 0)
    result.exec_std_ms = st.get('std', 0)
    result.exec_min_ms = st.get('min', 0)
    result.exec_max_ms = st.get('max', 0)
    result.exec_p95_ms = st.get('p95', 0)
    result.exec_p99_ms = st.get('p99', 0)

    _gc_collect()
    result.memory_rss_after_mb = _get_rss_mb()
    result.memory_delta_mb = result.memory_rss_after_mb - result.memory_rss_before_mb

    # -- Верификация --
    result.reference_value = verify_against
    if verify_against is not None and reference_val is not None:
        try:
            if isinstance(reference_val, (int, float)):
                result.result_verified = abs(float(reference_val) - float(verify_against)) < 1e-6
            elif isinstance(reference_val, (list, np.ndarray)):
                arr1 = np.asarray(reference_val, dtype=float)
                arr2 = np.asarray(verify_against, dtype=float)
                result.result_verified = bool(np.allclose(arr1, arr2, atol=1e-6))
        except Exception:
            result.result_verified = False

    return result


def compare_results(
    result_a: BenchmarkResult,
    result_b: BenchmarkResult
) -> Dict[str, Any]:
    """Сравнить два результата (например python_pure vs wasmtime)."""
    a_mean = result_a.exec_mean_ms
    b_mean = result_b.exec_mean_ms

    if b_mean == 0:
        speedup = float('inf')
    else:
        speedup = a_mean / b_mean

    improvement = ((a_mean - b_mean) / a_mean * 100) if a_mean > 0 else 0

    # Статистическая значимость
    sig = t_test(result_a.exec_all_ms, result_b.exec_all_ms)
    mw = mann_whitney_u(result_a.exec_all_ms, result_b.exec_all_ms)

    return {
        'task': result_a.task,
        'data_size': result_a.data_size,
        'runtime_a': result_a.runtime,
        'runtime_b': result_b.runtime,
        'mean_a_ms': a_mean,
        'mean_b_ms': b_mean,
        'speedup': speedup,
        'improvement_pct': improvement,
        't_test': sig,
        'mann_whitney': mw,
        'cold_start_a_ms': result_a.cold_start_ms,
        'cold_start_b_ms': result_b.cold_start_ms,
        'data_transfer_b_ms': result_b.data_transfer_ms,
    }
