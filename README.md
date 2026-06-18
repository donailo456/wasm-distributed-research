# WebAssembly в распределённых системах обработки данных

Исследование производительности WebAssembly как изолированной среды выполнения вычислительных задач в распределённых системах.

## Цель

Экспериментально оценить применимость WebAssembly для выполнения небольших вычислительных задач в распределённой обработке данных, сравнивая с нативным Python-выполнением.

## Структура проекта

```
wasm-distributed-research/
├── README.md                 # Этот файл
├── requirements.txt          # Python зависимости
├── data/                     # Генерация и хранение данных
│   └── generate_dataset.py
├── native/                   # Нативные Python реализации
│   └── python_tasks.py
├── wasm/                     # WebAssembly модули
│   ├── tasks.c              # C исходники
│   ├── build.sh             # Скрипт сборки
│   └── *.wasm               # Скомпилированные модули
├── runtimes/                 # WASM runtime runners
│   ├── wasmtime_runner.py
│   ├── wasmer_runner.py
│   └── wasmedge_runner.py
├── distributed/              # Распределённая система
│   ├── coordinator.py
│   └── worker.py
├── benchmarks/               # Система бенчмарков
│   ├── run_benchmark.py
│   ├── metrics.py
│   └── visualizer.py
├── notebooks/                # Jupyter notebooks для анализа
│   └── analyze_results.ipynb
└── results/                  # Результаты экспериментов
```

## Установка

### 1. Python зависимости

```bash
pip install -r requirements.txt
```

### 2. Компилятор WebAssembly

**Вариант A: Emscripten (рекомендуется)**

```bash
# macOS
brew install emscripten

# Или через git
git clone https://github.com/emscripten-core/emsdk.git
cd emsdk
./emsdk install latest
./emsdk activate latest
source ./emsdk_env.sh
```

**Вариант B: WASI SDK**

```bash
# macOS
brew install wasi-sdk
```

### 3. WASM Runtimes

```bash
# Wasmtime
brew install wasmtime

# Wasmer
curl https://get.wasmer.io -sSfL | sh

# WasmEdge (опционально)
brew install wasmedge
```

## Использование

### 1. Генерация данных

```bash
python data/generate_dataset.py --sizes 1000,10000,100000,1000000 --output data/datasets
```

### 2. Сборка WASM модулей

```bash
cd wasm
./build.sh
```

### 3. Запуск бенчмарков

```bash
# Простой бенчмарк
python benchmarks/run_benchmark.py --mode single --tasks all --sizes 1000,10000,100000

# Распределённый бенчмарк
python benchmarks/run_benchmark.py --mode distributed --workers 4 --tasks all

# Полный бенчмарк со всеми runtime
python benchmarks/run_benchmark.py --mode all --runtime all --iterations 50
```

### 4. Анализ результатов

```bash
jupyter notebook notebooks/analyze_results.ipynb
```

## Задачи для сравнения

1. **Фильтрация массива** - фильтрация чисел по условию
2. **Агрегация** - sum, mean, min, max
3. **Статистика** - дисперсия, стандартное отклонение
4. **Трансформация** - map/reduce операции
5. **CPU-bound** - подсчёт хэшей (SHA-256)

## Метрики

- **Время холодного старта** - загрузка runtime + инициализация
- **Время горячего запуска** - повторное выполнение
- **Время выполнения** - чистое время вычисления
- **End-to-end время** - передача данных + выполнение + результат
- **Память** - RSS процесса
- **Накладные расходы** - передача данных Python ↔ Wasm

## Ожидаемые результаты

Исследование должно показать:
- Где WebAssembly выигрывает у Python
- Где проигрывает из-за накладных расходов
- Влияние размера данных на производительность
- Разницу между различными WASM runtime
- Условия применимости WebAssembly в распределённых системах

## Лицензия

MIT
