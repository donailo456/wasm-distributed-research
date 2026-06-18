/**
 * WebAssembly модуль для вычислительных задач.
 *
 * Модель памяти: модуль работает НАПРЯМУЮ с линейной памятью WASM
 * через переданные смещения (offset). Хост записывает данные
 * в линейную память и передаёт offset/count в функции.
 *
 * Компиляция (Emscripten bundled clang):
 *   clang --target=wasm32 -O3 -nostdlib -static \
 *     -Wl,--no-entry -Wl,--export-all -Wl,--allow-undefined \
 *     -o tasks.wasm tasks.c
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ============ Хост-импорты (предоставляются Python) ============ */

extern double sin(double);
extern double cos(double);

static double _fabs(double x) { return x < 0 ? -x : x; }

/* ============ Фильтрация ============ */

int32_t filter_array_f64(
    uint32_t off_in, uint32_t count,
    double threshold, uint32_t off_out
) {
    const double *in = (const double *)(uintptr_t)off_in;
    double *out = (double *)(uintptr_t)off_out;
    int32_t n = 0;
    for (uint32_t i = 0; i < count; i++)
        if (in[i] > threshold)
            out[n++] = in[i];
    return n;
}

/* ============ Агрегация ============ */

double aggregate_sum_f64(uint32_t off, uint32_t count) {
    const double *a = (const double *)(uintptr_t)off;
    double s = 0.0;
    for (uint32_t i = 0; i < count; i++) s += a[i];
    return s;
}

double aggregate_mean_f64(uint32_t off, uint32_t count) {
    if (count == 0) return 0.0;
    return aggregate_sum_f64(off, count) / (double)count;
}

double aggregate_min_f64(uint32_t off, uint32_t count) {
    const double *a = (const double *)(uintptr_t)off;
    if (count == 0) return 0.0;
    double m = a[0];
    for (uint32_t i = 1; i < count; i++)
        if (a[i] < m) m = a[i];
    return m;
}

double aggregate_max_f64(uint32_t off, uint32_t count) {
    const double *a = (const double *)(uintptr_t)off;
    if (count == 0) return 0.0;
    double m = a[0];
    for (uint32_t i = 1; i < count; i++)
        if (a[i] > m) m = a[i];
    return m;
}

/* ============ Статистика ============ */

double variance_f64(uint32_t off, uint32_t count) {
    if (count == 0) return 0.0;
    double mean = aggregate_mean_f64(off, count);
    const double *a = (const double *)(uintptr_t)off;
    double ss = 0.0;
    for (uint32_t i = 0; i < count; i++) {
        double d = a[i] - mean;
        ss += d * d;
    }
    return ss / (double)count;
}

double std_dev_f64(uint32_t off, uint32_t count) {
    return sqrt(variance_f64(off, count));
}

/* ============ Трансформация ============ */

void transform_square_f64(uint32_t off_in, uint32_t count, uint32_t off_out) {
    const double *in = (const double *)(uintptr_t)off_in;
    double *out = (double *)(uintptr_t)off_out;
    for (uint32_t i = 0; i < count; i++)
        out[i] = in[i] * in[i];
}

void transform_sqrt_f64(uint32_t off_in, uint32_t count, uint32_t off_out) {
    const double *in = (const double *)(uintptr_t)off_in;
    double *out = (double *)(uintptr_t)off_out;
    for (uint32_t i = 0; i < count; i++)
        out[i] = sqrt(_fabs(in[i]));
}

void transform_normalize_f64(uint32_t off_in, uint32_t count, uint32_t off_out) {
    const double *in = (const double *)(uintptr_t)off_in;
    double *out = (double *)(uintptr_t)off_out;
    if (count == 0) return;
    double mean = aggregate_mean_f64(off_in, count);
    double var = 0.0;
    for (uint32_t i = 0; i < count; i++) {
        double d = in[i] - mean;
        var += d * d;
    }
    var /= count;
    double sd = sqrt(var);
    if (sd == 0.0) {
        for (uint32_t i = 0; i < count; i++) out[i] = 0.0;
    } else {
        for (uint32_t i = 0; i < count; i++)
            out[i] = (in[i] - mean) / sd;
    }
}

double transform_map_reduce_f64(uint32_t off, uint32_t count) {
    const double *a = (const double *)(uintptr_t)off;
    double s = 0.0;
    for (uint32_t i = 0; i < count; i++)
        s += a[i] * a[i];
    return s;
}

/* ============ CPU-bound ============ */

uint64_t fnv1a_hash(const uint8_t *data, uint32_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

void cpu_hash_strings(uint32_t off_info, uint32_t count, uint32_t off_out) {
    /* info: pairs of (offset, length) */
    const uint32_t *info = (const uint32_t *)(uintptr_t)off_info;
    uint64_t *out = (uint64_t *)(uintptr_t)off_out;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t str_off = info[i * 2];
        uint32_t str_len = info[i * 2 + 1];
        out[i] = fnv1a_hash((const uint8_t *)(uintptr_t)str_off, str_len);
    }
}

uint64_t cpu_fibonacci(uint32_t n) {
    if (n <= 1) return (uint64_t)n;
    uint64_t a = 0, b = 1;
    for (uint32_t i = 2; i <= n; i++) {
        uint64_t t = a + b;
        a = b;
        b = t;
    }
    return b;
}

uint32_t cpu_prime_count(uint32_t n) {
    if (n < 2) return 0;
    /* Используем верхнюю половину памяти (offset >= 32MB) */
    uint32_t sieve_off = 33554432;
    uint8_t *sieve = (uint8_t *)(uintptr_t)sieve_off;
    memset(sieve, 1, n + 1);
    sieve[0] = 0; sieve[1] = 0;
    for (uint32_t i = 2; (uint64_t)i * i <= n; i++)
        if (sieve[i])
            for (uint32_t j = i * i; j <= n; j += i)
                sieve[j] = 0;
    uint32_t cnt = 0;
    for (uint32_t i = 2; i <= n; i++)
        cnt += sieve[i];
    return cnt;
}

/* ============ Бенчмарк (без передачи данных) ============ */

double benchmark_sum(uint32_t count) {
    double s = 0.0;
    for (uint32_t i = 0; i < count; i++)
        s += (double)i * 0.5;
    return s;
}

double benchmark_compute(uint32_t count) {
    double r = 1.0;
    for (uint32_t i = 1; i < count; i++)
        r += sin((double)i) * cos((double)i);
    return r;
}

int main(void) { return 0; }
