"""
Worker для распределённой системы.
Выполняет задачи в отдельном процессе.
"""

import sys
import time
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from runtimes.unified_runner import create_runner
from benchmarks.metrics import _gc_collect


@dataclass
class TaskResult:
    task_id: str
    worker_id: str
    runtime: str
    task_name: str
    data_size: int
    success: bool
    result: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    total_time_ms: float = 0.0
    cold_start_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if isinstance(d['result'], np.ndarray):
            d['result'] = d['result'].tolist()
        return d


class Worker:
    def __init__(self, worker_id: str, wasm_path: Optional[str] = None):
        self.worker_id = worker_id
        self.wasm_path = wasm_path
        self._runners: Dict[str, Any] = {}

    def _get_runner(self, runtime: str):
        if runtime not in self._runners:
            wp = self.wasm_path if runtime.startswith('wasm') else None
            self._runners[runtime] = create_runner(runtime, wasm_path=wp)
        return self._runners[runtime]

    def execute_task(
        self,
        task_id: str,
        task_name: str,
        runtime: str,
        data: np.ndarray,
        measure_cold_start: bool = True,
        **kwargs
    ) -> TaskResult:
        total_start = time.perf_counter()
        cold_start_ms = 0.0

        try:
            runner = self._get_runner(runtime)

            if measure_cold_start and runtime.startswith('wasm'):
                cold_start_ms = runner.measure_cold_start_ms()
            else:
                runner.initialize()

            _gc_collect()
            exec_start = time.perf_counter()
            result = runner.run(task_name, data, **kwargs)
            exec_end = time.perf_counter()

            return TaskResult(
                task_id=task_id,
                worker_id=self.worker_id,
                runtime=runtime,
                task_name=task_name,
                data_size=len(data),
                success=True,
                result=result,
                execution_time_ms=(exec_end - exec_start) * 1000,
                total_time_ms=(time.perf_counter() - total_start) * 1000,
                cold_start_ms=cold_start_ms,
            )
        except Exception as e:
            return TaskResult(
                task_id=task_id,
                worker_id=self.worker_id,
                runtime=runtime,
                task_name=task_name,
                data_size=len(data),
                success=False,
                error=str(e),
                total_time_ms=(time.perf_counter() - total_start) * 1000,
                cold_start_ms=cold_start_ms,
            )


def _worker_process_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Функция для ProcessPoolExecutor."""
    worker = Worker('process', task.get('wasm_path'))
    result = worker.execute_task(
        task_id=task['task_id'],
        task_name=task['task_name'],
        runtime=task['runtime'],
        data=task['data'],
        measure_cold_start=task.get('measure_cold_start', False),
        **task.get('kwargs', {}),
    )
    return result.to_dict()
