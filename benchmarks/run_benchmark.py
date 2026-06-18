"""
Главный скрипт эксперимента.
Полный факторный план: задача × runtime × размер_данных.
"""

import gc
import sys
import csv
import json
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from itertools import product

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.generate_dataset import get_test_data
from runtimes.unified_runner import create_runner, RUNTIME_TYPES, ARRAY_TASKS, SCALAR_TASKS
from native.python_tasks import ALL_TASK_NAMES, TASK_CATEGORIES, TASK_INPUT_TYPE
from benchmarks.metrics import (
    run_benchmark_series, compare_results, compute_stats, t_test,
    BenchmarkResult
)


SCALAR_DEFAULTS = {
    'fibonacci':   {'n': 35},
    'prime_count': {'n': 100000},
}

DATA_SIZES = [1_000, 10_000, 100_000, 1_000_000]


def get_reference(task: str, data: np.ndarray, **kwargs) -> float:
    """Получить эталонный результат через python_pure."""
    runner = create_runner('python_pure')
    runner.initialize()
    return runner.run(task, data, **kwargs)


def run_experiment(
    tasks: list,
    runtimes: list,
    data_sizes: list,
    wasm_path: str = None,
    n_warmup: int = 10,
    n_measured: int = 30,
    output_dir: str = './results',
):
    """Запустить полный факторный эксперимент."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    combinations = list(product(tasks, runtimes, data_sizes))
    total = len(combinations)

    print("=" * 70)
    print("ЭКСПЕРИМЕНТ: WebAssembly vs Python")
    print("=" * 70)
    print(f"  Задачи:       {tasks}")
    print(f"  Runtime:      {runtimes}")
    print(f"  Размеры:      {data_sizes}")
    print(f"  Warmup:       {n_warmup}")
    print(f"  Измерений:    {n_measured}")
    print(f"  Комбинаций:   {total}")
    print()

    all_results: List[BenchmarkResult] = []
    reference_cache: Dict[tuple, Any] = {}

    for idx, (task, runtime, size) in enumerate(combinations, 1):
        tag = f"[{idx}/{total}] {task}/{runtime}/n={size}"
        print(f"{tag} ... ", end='', flush=True)

        try:
            # Подготовка данных
            is_scalar = task in SCALAR_TASKS
            if is_scalar:
                data = np.array([0.0])
                kwargs = SCALAR_DEFAULTS.get(task, {})
                # Для scalar задач эталон считаем один раз
                cache_key = (task, size)
            else:
                data = get_test_data(size, 'float')
                kwargs = {}
                cache_key = (task, size)

            # Эталон (python_pure) — кэшируем
            if cache_key not in reference_cache:
                reference_cache[cache_key] = get_reference(task, data, **kwargs)
            ref_val = reference_cache[cache_key]

            # Создаём runner
            wp = wasm_path if runtime.startswith('wasm') else None
            runner = create_runner(runtime, wasm_path=wp)

            # Запускаем серию
            result = run_benchmark_series(
                runner=runner,
                task=task,
                data=data,
                n_warmup=n_warmup,
                n_measured=n_measured,
                measure_cold_start=True,
                measure_data_transfer=True,
                verify_against=ref_val,
                **kwargs,
            )
            all_results.append(result)

            status = "OK" if result.result_verified else "MISMATCH"
            print(f"{result.exec_median_ms:.4f} ms  [{status}]")

        except Exception as e:
            print(f"ERROR: {e}")
            # Добавляем пустой результат
            r = BenchmarkResult(task=task, runtime=runtime, data_size=size,
                                result_verified=False)
            all_results.append(r)

    # Сохраняем результаты
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _save_csv(all_results, output_dir / f"experiment_{timestamp}.csv")
    _save_json(all_results, output_dir / f"experiment_{timestamp}.json")

    # Генерируем сравнительный анализ
    comparisons = _generate_comparisons(all_results)
    _save_json(comparisons, output_dir / f"comparisons_{timestamp}.json")

    # Сводная таблица
    _print_summary(all_results, comparisons)

    return all_results


def _save_csv(results: list, path: Path):
    if not results:
        return
    rows = [r.to_csv_row() for r in results]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV: {path}")


def _save_json(data, path: Path):
    def _default(obj):
        if isinstance(obj, BenchmarkResult):
            d = obj.to_csv_row()
            d['exec_all_ms'] = obj.exec_all_ms
            return d
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (list, dict, str, int, float, bool, type(None))):
            return obj
        return str(obj)

    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=_default)
    print(f"JSON: {path}")


def _generate_comparisons(results: list) -> list:
    """Сравнить python_pure с каждым WASM runtime по каждой комбинации."""
    comparisons = []

    # Группируем по (task, data_size)
    groups = {}
    for r in results:
        key = (r.task, r.data_size)
        groups.setdefault(key, []).append(r)

    for key, group in groups.items():
        task, size = key
        pure_results = [r for r in group if r.runtime == 'python_pure']
        other_results = [r for r in group if r.runtime != 'python_pure']

        for pr in pure_results:
            for orr in other_results:
                if pr.n_iterations > 0 and orr.n_iterations > 0:
                    comp = compare_results(pr, orr)
                    comparisons.append(comp)

    return comparisons


def _print_summary(results: list, comparisons: list):
    print("\n" + "=" * 70)
    print("СВОДКА РЕЗУЛЬТАТОВ")
    print("=" * 70)

    valid = [r for r in results if r.n_iterations > 0 and r.result_verified]
    invalid = [r for r in results if r.n_iterations > 0 and not r.result_verified]

    print(f"\nВалидных результатов: {len(valid)}/{len(results)}")
    if invalid:
        print(f"НЕВЕРНЫЕ результаты (WASM != Python): {len(invalid)}")
        for r in invalid:
            print(f"  - {r.task}/{r.runtime}/n={r.data_size}")

    if comparisons:
        print("\n--- Сравнение python_pure vs WASM ---")
        print(f"{'Задача':<14} {'Размер':>10} {'Runtime':<14} "
              f"{'Python ms':>10} {'WASM ms':>10} "
              f"{'Speedup':>8} {'p<0.05':>7}")
        print("-" * 80)
        for c in comparisons:
            sig = "YES" if c['t_test']['significant_005'] else "no"
            print(f"{c['task']:<14} {c['data_size']:>10,} {c['runtime_b']:<14} "
                  f"{c['mean_a_ms']:>10.4f} {c['mean_b_ms']:>10.4f} "
                  f"{c['speedup']:>7.2f}x {sig:>7}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Эксперимент: WebAssembly vs Python')
    parser.add_argument('--tasks', type=str,
                        default='sum,mean,variance,map_reduce,filter,fibonacci,prime_count',
                        help='Задачи через запятую')
    parser.add_argument('--runtimes', type=str,
                        default='python_pure,python_numpy',
                        help='Runtime через запятую')
    parser.add_argument('--sizes', type=str,
                        default='1000,10000,100000,1000000',
                        help='Размеры данных через запятую')
    parser.add_argument('--wasm-path', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--measured', type=int, default=30)
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(',')]
    runtimes = [r.strip() for r in args.runtimes.split(',')]
    sizes = [int(s.strip()) for s in args.sizes.split(',')]

    wasm_path = args.wasm_path
    if not wasm_path:
        default = Path(__file__).parent.parent / 'wasm' / 'build' / 'tasks.wasm'
        if default.exists():
            wasm_path = str(default)

    run_experiment(
        tasks=tasks,
        runtimes=runtimes,
        data_sizes=sizes,
        wasm_path=wasm_path,
        n_warmup=args.warmup,
        n_measured=args.measured,
        output_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()
