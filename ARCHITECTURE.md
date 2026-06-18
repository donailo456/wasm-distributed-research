# Архитектура проекта

## Обзор

Проект реализует экспериментальную платформу для сравнения производительности WebAssembly и Python в распределённых вычислениях.

## Компоненты системы

### 1. Генератор данных (`data/`)

**Модуль:** `generate_dataset.py`

- Генерация тестовых данных разных размеров
- Поддержка float, int, string массивов
- Сохранение в binary и JSON форматы
- Детерминированная генерация (seed)

**Ключевые функции:**
- `get_test_data(size, dtype)` - быстрая генерация в памяти
- `generate_all_datasets()` - генерация набора датасетов

### 2. Нативные задачи (`native/`)

**Модуль:** `python_tasks.py`

Реализации вычислительных задач:

- `PythonTasks` - NumPy-based реализации
- `PythonTasksPure` - чистые Python реализации

**Задачи:**
- Фильтрация массивов
- Агрегация (sum, mean, min, max)
- Статистика (variance, std_dev)
- Трансформация (square, normalize, map_reduce)
- CPU-bound (fibonacci, prime_count, hash)

### 3. WebAssembly модули (`wasm/`)

**Файлы:**
- `tasks.c` - C исходный код
- `build.sh` - скрипт сборки

**Экспортируемые функции:**
```c
// Агрегация
double aggregate_sum_f64(uint32_t offset, uint32_t count);
double aggregate_mean_f64(uint32_t offset, uint32_t count);

// Статистика
double variance_f64(uint32_t offset, uint32_t count);
double std_dev_f64(uint32_t offset, uint32_t count);

// Трансформация
void transform_square_f64(uint32_t offset_input, uint32_t count, uint32_t offset_output);
double transform_map_reduce_f64(uint32_t offset, uint32_t count);

// Фильтрация
int32_t filter_array_f64(uint32_t offset_input, uint32_t count, double threshold, uint32_t offset_output);

// CPU-bound
uint64_t cpu_fibonacci(uint32_t n);
uint32_t cpu_prime_count(uint32_t n);
```

### 4. Runtime runners (`runtimes/`)

#### WasmtimeRunner (`wasmtime_runner.py`)

Интерфейс к wasmtime runtime.

```python
runner = WasmtimeRunner("tasks.wasm")
runner.initialize()  # Cold start
result = runner.aggregate_sum(data)
runner.reset()  # Для повторного измерения cold start
```

#### WasmerRunner (`wasmer_runner.py`)

Интерфейс к wasmer runtime.

Аналогичный API, но использует wasmer библиотеку.

#### UnifiedRunner (`unified_runner.py`)

Единый интерфейс для всех реализаций.

```python
from runtimes.unified_runner import create_runner

# Python
runner = create_runner('python_numpy')

# WASM
runner = create_runner('wasmtime', wasm_path='tasks.wasm')

# Использование (одинаковое для всех)
result = runner.sum(data)
result = runner.mean(data)
result = runner.variance(data)
```

### 5. Распределённая система (`distributed/`)

#### Worker (`worker.py`)

Выполняет задачи в отдельном процессе.

```python
worker = Worker('worker_1', wasm_path='tasks.wasm')
result = worker.execute_task(
    task_id='task_1',
    task_name='sum',
    runtime='python_numpy',
    data=data_array,
    measure_cold_start=True
)
# result: TaskResult с метриками
```

#### Coordinator (`coordinator.py`)

Управляет несколькими worker'ами.

```python
with Coordinator(num_workers=4) as coord:
    # Однопоточное выполнение
    result = coord.execute_single('sum', 'python_numpy', data)
    
    # Распределённое выполнение
    result = coord.execute_distributed('sum', 'python_numpy', data)
    # result включает worker_times_ms, total_time_ms, и т.д.
```

### 6. Система бенчмарков (`benchmarks/`)

#### MetricsCollector (`metrics.py`)

Сбор метрик:
- Время выполнения (cold/warm)
- Использование памяти
- CPU usage

```python
collector = MetricsCollector()
metrics = collector.measure_function(
    func,
    task_name='sum',
    runtime='python_numpy',
    iterations=30,
    warmup_iterations=5
)
```

#### BenchmarkRunner (`run_benchmark.py`)

Основной скрипт для запуска бенчмарков.

```bash
python benchmarks/run_benchmark.py \
  --tasks sum,mean \
  --runtimes python_numpy,wasmtime \
  --sizes 1000,10000,100000 \
  --iterations 30 \
  --warmup 5
```

#### Visualizer (`visualizer.py`)

Визуализация результатов.

```bash
python benchmarks/visualizer.py --latest
```

## Поток данных

```
[Генерация данных]
       ↓
[Выбор Runtime]
       ↓
[Создание Runner]
       ↓
[Выполнение задачи]
       ↓
[Сбор метрик]
       ↓
[Сохранение результатов]
       ↓
[Визуализация]
```

## Распределённое выполнение

```
[Coordinator]
    ↓ (разбиение данных)
[Chunk 1] → [Worker 1]
[Chunk 2] → [Worker 2]
[Chunk 3] → [Worker 3]
[Chunk 4] → [Worker 4]
    ↓ (сбор результатов)
[Coordinator] → [Merge results]
```

## Измеряемые метрики

### Временные метрики

1. **Cold Start Time**
   - Загрузка WASM модуля
   - Инициализация runtime
   - Компиляция/валидизация

2. **Warm Start Time**
   - Повторное выполнение
   - Уже инициализированный runtime

3. **Execution Time**
   - Чистое время вычисления
   - Без накладных расходов

4. **Data Transfer Time**
   - Копирование данных Python → WASM
   - Получение результатов

5. **Total Time**
   - End-to-end время
   - Все накладные расходы включены

### Метрики памяти

1. **Memory Before/After**
   - RSS процесса до и после

2. **Memory Delta**
   - Изменение памяти

3. **Peak Memory**
   - Пиковое использование

### CPU метрики

1. **CPU Percent**
   - Использование CPU

## Форматы данных

### CSV

```csv
benchmark_id,task_name,runtime,data_size,timestamp,...
bench_1,sum,python_numpy,1000,2024-01-01T00:00:00,...
```

### JSON

```json
{
  "benchmark_id": "bench_1",
  "task_name": "sum",
  "runtime": "python_numpy",
  "execution_time_ms": 0.5,
  "memory_delta_mb": 10.5,
  ...
}
```

## Расширение системы

### Добавление новой задачи

1. **Python:** Добавить в `native/python_tasks.py`
2. **WASM:** Добавить в `wasm/tasks.c`
3. **Runner:** Добавить метод в `UnifiedRunner`
4. **Бенчмарк:** Добавить в `run_benchmark.py`

### Добавление нового runtime

1. Создать `runtimes/new_runtime_runner.py`
2. Наследовать от базового класса
3. Реализовать методы aggregate_sum, mean, и т.д.
4. Добавить в `UnifiedRunner`

## Отладка

### Уровни логирования

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Профилирование

```python
from benchmarks.metrics import MetricsCollector

collector = MetricsCollector()
with collector.measure_block("my_block"):
    # ваш код
    pass
```

### Тестирование

```bash
# Быстрый тест всех компонентов
python tests/quick_test.py

# Тест конкретного модуля
python -m pytest tests/test_worker.py
```
