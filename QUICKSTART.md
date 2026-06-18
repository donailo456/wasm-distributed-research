# Быстрый старт

## Установка

### 1. Создание виртуального окружения

```bash
cd wasm-distributed-research
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows
```

### 2. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 3. Проверка установки

```bash
python tests/quick_test.py
```

## Запуск бенчмарков

### Простой бенчмарк (Python)

```bash
python benchmarks/run_benchmark.py \
  --tasks sum,mean,variance \
  --runtimes python_numpy \
  --sizes 1000,10000,100000 \
  --iterations 30 \
  --warmup 5
```

### Полный бенчмарк (с WASM)

```bash
# Сначала соберите WASM
# Нужен emscripten: brew install emscripten
cd wasm
./build.sh
cd ..

# Установите wasmtime
pip install wasmtime

# Запустите бенчмарк
python benchmarks/run_benchmark.py \
  --tasks sum,mean,variance,map_reduce \
  --runtimes python_numpy,wasmtime \
  --sizes 1000,10000,100000,1000000 \
  --iterations 50 \
  --warmup 10
```

### Распределённый бенчмарк

```bash
python benchmarks/run_benchmark.py \
  --mode distributed \
  --workers 4 \
  --tasks sum,mean \
  --runtimes python_numpy \
  --sizes 10000,100000
```

## Анализ результатов

### Генерация графиков

```bash
python benchmarks/visualizer.py --latest
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/analyze_results.ipynb
```

## Структура результатов

После запуска бенчмарков в директории `results/` появятся:

- `benchmark_*.csv` - результаты в CSV формате
- `benchmark_*.json` - результаты в JSON формате
- `benchmark_*_summary.json` - сводная статистика
- `*.png` - графики (после запуска visualizer)

## Доступные задачи

- `sum` - сумма элементов
- `mean` - среднее значение
- `min` - минимум
- `max` - максимум
- `variance` - дисперсия
- `std_dev` - стандартное отклонение
- `square` - квадраты элементов
- `map_reduce` - квадраты + сумма
- `filter` - фильтрация
- `fibonacci` - число Фибоначчи
- `prime_count` - подсчёт простых чисел

## Доступные runtime

- `python_numpy` - Python с NumPy
- `python_pure` - Чистый Python
- `wasmtime` - Wasmtime runtime
- `wasmer` - Wasmer runtime

## Примеры использования

### Сравнение Python vs WASM

```bash
python benchmarks/run_benchmark.py \
  --tasks sum,mean,variance,map_reduce \
  --runtimes python_numpy,wasmtime \
  --sizes 1000,10000,100000,1000000 \
  --iterations 50
```

### Исследование масштабирования

```bash
python benchmarks/run_benchmark.py \
  --tasks sum \
  --runtimes python_numpy,wasmtime \
  --sizes 1000,10000,100000,1000000,10000000 \
  --iterations 30
```

### Cold start vs Warm start

```bash
python benchmarks/run_benchmark.py \
  --tasks sum \
  --runtimes wasmtime \
  --sizes 100000 \
  --iterations 30 \
  --warmup 0
```

## Устранение неполадок

### Ошибка: WASM файл не найден

```bash
cd wasm
./build.sh
```

### Ошибка: модуль wasmtime не найден

```bash
pip install wasmtime
```

### Ошибка: модуль wasmer не найден

```bash
pip install wasmer wasmer-compiler-cranelift
```

### Установка Emscripten (macOS)

```bash
brew install emscripten
```

### Установка Wasmtime CLI (macOS)

```bash
brew install wasmtime
```
