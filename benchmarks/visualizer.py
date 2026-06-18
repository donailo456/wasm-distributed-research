"""
Визуализация результатов бенчмарков.
Работает с CSV файлами из run_benchmark.py.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import json

sns.set_style("whitegrid")
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'font.size': 10,
    'figure.dpi': 150,
})


class BenchmarkVisualizer:
    def __init__(self, results_dir: str = "./results"):
        self.results_dir = Path(results_dir)
        self.data: Optional[pd.DataFrame] = None

    def load_csv(self, filepath: str):
        self.data = pd.read_csv(filepath)
        return self.data

    def load_json(self, filepath: str):
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.data = pd.DataFrame(data)
        return self.data

    def find_latest(self, pattern: str = "experiment_*.csv") -> Optional[Path]:
        files = list(self.results_dir.glob(pattern))
        return max(files, key=lambda p: p.stat().st_mtime) if files else None

    def plot_runtime_comparison(self, save_path=None):
        if self.data is None:
            return
        df = self.data[self.data['result_verified'] == True]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 1. Execution time by runtime
        ax1 = axes[0]
        rt_stats = df.groupby('runtime')['exec_median_ms'].mean().sort_values()
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        rt_stats.plot(kind='barh', ax=ax1, color=colors[:len(rt_stats)])
        ax1.set_xlabel('Median Execution Time (ms)')
        ax1.set_title('Execution Time by Runtime')
        ax1.set_xscale('log')

        # 2. By task and runtime
        ax2 = axes[1]
        pivot = df.pivot_table(values='exec_median_ms', index='task', columns='runtime', aggfunc='mean')
        pivot.plot(kind='bar', ax=ax2, alpha=0.8)
        ax2.set_ylabel('Median Execution Time (ms)')
        ax2.set_title('Execution Time by Task and Runtime')
        ax2.set_yscale('log')
        ax2.legend(title='Runtime')
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_scaling(self, save_path=None):
        if self.data is None:
            return
        df = self.data[self.data['result_verified'] == True]
        # Только задачи с массивами (data_size > 1)
        df = df[df['data_size'] > 1]

        tasks = df['task'].unique()
        n = len(tasks)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

        for idx, task in enumerate(tasks):
            ax = axes[idx // cols, idx % cols]
            task_df = df[df['task'] == task]
            for rt in task_df['runtime'].unique():
                rt_df = task_df[task_df['runtime'] == rt].sort_values('data_size')
                ax.plot(rt_df['data_size'], rt_df['exec_median_ms'],
                       marker='o', label=rt, linewidth=2, markersize=6)
            ax.set_xlabel('Data Size')
            ax.set_ylabel('Time (ms)')
            ax.set_title(task)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.legend()
            ax.grid(True, alpha=0.3)

        for idx in range(n, rows * cols):
            axes[idx // cols, idx % cols].axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_cold_start(self, save_path=None):
        if self.data is None:
            return
        df = self.data[self.data['cold_start_ms'] > 0]
        if df.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 5))
        cold = df.groupby('runtime')['cold_start_ms'].mean()
        cold.plot(kind='bar', ax=ax, color=['#e74c3c', '#3498db'])
        ax.set_ylabel('Cold Start Time (ms)')
        ax.set_title('WASM Cold Start Overhead')
        ax.tick_params(axis='x', rotation=0)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_data_transfer(self, save_path=None):
        if self.data is None:
            return
        df = self.data[self.data['data_transfer_ms'] > 0]
        if df.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 5))
        for rt in df['runtime'].unique():
            rt_df = df[df['runtime'] == rt].sort_values('data_size')
            ax.plot(rt_df['data_size'], rt_df['data_transfer_ms'],
                   marker='o', label=rt, linewidth=2)
        ax.set_xlabel('Data Size')
        ax.set_ylabel('Data Transfer Time (ms)')
        ax.set_title('Data Transfer Overhead (Python → WASM)')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_cpu_bound_comparison(self, save_path=None):
        if self.data is None:
            return
        df = self.data[(self.data['task'].isin(['fibonacci', 'prime_count'])) &
                       (self.data['result_verified'] == True)]

        if df.empty:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for idx, task in enumerate(['fibonacci', 'prime_count']):
            ax = axes[idx]
            task_df = df[df['task'] == task]
            rt_means = task_df.groupby('runtime')['exec_median_ms'].mean().sort_values()
            colors = ['#2ecc71', '#3498db', '#e74c3c']
            rt_means.plot(kind='bar', ax=ax, color=colors[:len(rt_means)], alpha=0.8)
            ax.set_ylabel('Time (ms)')
            ax.set_title(f'{task}: Python vs WASM')
            ax.tick_params(axis='x', rotation=0)
            ax.set_yscale('log')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def generate_all_plots(self, output_dir: str = None):
        out = Path(output_dir) if output_dir else self.results_dir
        out.mkdir(parents=True, exist_ok=True)

        self.plot_runtime_comparison(save_path=out / "runtime_comparison.png")
        self.plot_scaling(save_path=out / "scaling.png")
        self.plot_cold_start(save_path=out / "cold_start.png")
        self.plot_data_transfer(save_path=out / "data_transfer.png")
        self.plot_cpu_bound_comparison(save_path=out / "cpu_bound.png")
        print(f"Графики сохранены в: {out}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=str, help='CSV файл')
    parser.add_argument('--output-dir', type=str, default='./results')
    parser.add_argument('--latest', action='store_true')
    args = parser.parse_args()

    viz = BenchmarkVisualizer(args.output_dir)

    if args.latest or not args.results:
        f = viz.find_latest()
        if f:
            print(f"Загружаем: {f}")
            viz.load_csv(str(f))
        else:
            print("Файлы не найдены")
            exit(1)
    else:
        viz.load_csv(args.results)

    viz.generate_all_plots(args.output_dir)
