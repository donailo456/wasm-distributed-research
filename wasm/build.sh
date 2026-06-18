#!/bin/bash
# Сборка WebAssembly модуля tasks.wasm
# Использует clang из Emscripten для чистого WASM без JS runtime.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
mkdir -p "$BUILD_DIR"

echo "=== Сборка tasks.wasm ==="

# Ищем компилятор
EM_CLANG=""
if [ -x "/opt/homebrew/Cellar/emscripten/5.0.7/libexec/llvm/bin/clang" ]; then
    EM_CLANG="/opt/homebrew/Cellar/emscripten/5.0.7/libexec/llvm/bin/clang"
    EM_SYSROOT="/opt/homebrew/Cellar/emscripten/5.0.7/libexec/cache/sysroot"
elif command -v emcc &>/dev/null; then
    EM_CLANG="$(dirname $(which emcc))/../libexec/llvm/bin/clang"
    EM_SYSROOT="$(dirname $(which emcc))/../libexec/cache/sysroot"
fi

if [ -z "$EM_CLANG" ] || [ ! -x "$EM_CLANG" ]; then
    echo "ОШИБКА: clang из Emscripten не найден"
    echo "Установите: brew install emscripten"
    exit 1
fi

echo "Компилятор: $EM_CLANG"
echo "Sysroot: $EM_SYSROOT"

$EM_CLANG --target=wasm32 -O3 \
    -nostdlib -static \
    -isystem "$EM_SYSROOT/include" \
    -Wl,--no-entry \
    -Wl,--export-all \
    -Wl,--allow-undefined \
    -Wl,--initial-memory=67108864 \
    -o "$BUILD_DIR/tasks.wasm" \
    "$SCRIPT_DIR/tasks.c"

echo ""
echo "Размер: $(ls -lh "$BUILD_DIR/tasks.wasm" | awk '{print $5}')"
echo ""

# Проверяем
if command -v wasmtime &>/dev/null; then
    echo "Валидация..."
    wasmtime validate "$BUILD_DIR/tasks.wasm" && echo "✓ Модуль валиден" || echo "✗ Ошибка"
fi

echo ""
echo "=== Готово ==="
echo "Модуль: $BUILD_DIR/tasks.wasm"
