"""
Part 1: chinchilla_isoflops

用 data/isoflops_curves.json 里的合成训练数据，复现 Chinchilla 论文的
IsoFLOPs 方法，拟合 N_opt(C) 和 D_opt(C) 的幂律关系，并外推到 1e23、1e24 FLOPs。

用法:
    uv run python scripts/2_isoflops_scaling_law.py
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_PATH = Path(__file__).parent.parent / "data" / "isoflops_curves.json"


def load_runs() -> list[dict]:
    """读取 isoflops_curves.json，返回原始记录列表。"""
    with open(DATA_PATH) as f:
        return json.load(f)


def group_by_compute_budget(runs: list[dict]) -> dict[float, list[dict]]:
    """
    把所有运行记录按 compute_budget 分组。

    返回: {compute_budget: [run, run, ...]}
    """
    groups: dict[float, list[dict]] = defaultdict(list)
    for run in runs:
        groups[run["compute_budget"]].append(run)
    return groups


def find_optimal_points(groups: dict[float, list[dict]]) -> list[tuple[float, dict]]:
    """
    对每个 compute_budget 分组，找出 final_loss 最小的那条运行记录。

    返回: [(compute_budget, best_run), ...]，按 compute_budget 从小到大排序
    """
    optimal_points = []
    for compute_budget, runs_in_group in groups.items():
        best_run = min(runs_in_group, key=lambda r: r["final_loss"])
        optimal_points.append((compute_budget, best_run))
    optimal_points.sort(key=lambda item: item[0])
    return optimal_points


def fit_power_law(x_values: list[float], y_values: list[float]) -> tuple[float, float]:
    """
    对 (x_values, y_values) 拟合幂律 y = a * x^b。

    做法：两边取自然对数，把幂律问题转化成线性回归问题。
        y = a * x^b
        ln(y) = ln(a) + b * ln(x)
    这是关于 ln(x) 的一次多项式（直线），可以用 np.polyfit 求解。

    返回: (a, b)
    """
    log_x = np.log(x_values)
    log_y = np.log(y_values)

    # polyfit(log_x, log_y, deg=1) 返回 [斜率, 截距]，对应直线 log_y = 斜率*log_x + 截距
    b, log_a = np.polyfit(log_x, log_y, deg=1)
    a = np.exp(log_a)
    return a, b


def plot_scaling_law(
    C_values: list[float],
    y_values: list[float],
    a: float,
    b: float,
    y_label: str,
    title: str,
    save_path: Path,
    extrapolate_to: float = 1e24,
) -> None:
    """
    画出真实数据点 + 拟合的幂律曲线，并外推到 extrapolate_to。

    横纵轴都用 log scale，因为幂律在 log-log 坐标下是一条直线，
    这样既能看清小数值区域的数据点，也能看清外推到大数值区域的趋势。
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    # 真实数据点
    ax.scatter(C_values, y_values, color="tab:blue", zorder=3, label="observed optimal points")

    # 拟合曲线: 从最小的 C 一直画到 extrapolate_to
    C_min = min(C_values)
    C_curve = np.logspace(np.log10(C_min), np.log10(extrapolate_to), num=200)
    y_curve = a * C_curve**b
    ax.plot(
        C_curve,
        y_curve,
        color="tab:orange",
        linestyle="--",
        label=f"fit: y = {a:.3g} * C^{b:.3f}",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Compute budget C (FLOPs)")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"图已保存到: {save_path}")
    plt.close(fig)


def main() -> None:
    runs = load_runs()
    print(f"总共读取到 {len(runs)} 条训练记录")

    groups = group_by_compute_budget(runs)
    print(f"共有 {len(groups)} 个不同的 compute_budget:")
    for compute_budget in sorted(groups):
        print(f"  C={compute_budget:.3e}  该组内有 {len(groups[compute_budget])} 个模型大小")

    optimal_points = find_optimal_points(groups)
    print("\n每个 compute_budget 下 loss 最小的运行 (即 N_opt(C)):")
    print(f"{'C (FLOPs)':>14}  {'N_opt (params)':>16}  {'final_loss':>12}")
    for compute_budget, best_run in optimal_points:
        print(
            f"{compute_budget:>14.3e}  {best_run['parameters']:>16,}  "
            f"{best_run['final_loss']:>12.4f}"
        )

    # 提取出用于拟合的 C 和 N_opt 序列
    C_values = [c for c, _ in optimal_points]
    N_opt_values = [run["parameters"] for _, run in optimal_points]

    # 用 C = 6*N*D 反推 D_opt = C / (6*N)
    D_opt_values = [c / (6 * n) for c, n in zip(C_values, N_opt_values)]

    # 分别拟合两条幂律: N_opt(C) = a_N * C^b_N,  D_opt(C) = a_D * C^b_D
    a_N, b_N = fit_power_law(C_values, N_opt_values)
    a_D, b_D = fit_power_law(C_values, D_opt_values)

    print(f"\n拟合结果: N_opt(C) = {a_N:.4g} * C^{b_N:.4f}")
    print(f"拟合结果: D_opt(C) = {a_D:.4g} * C^{b_D:.4f}")

    # 外推预测 1e23 和 1e24 FLOPs 下的最优配置
    for target_C in (1e23, 1e24):
        predicted_N = a_N * target_C**b_N
        predicted_D = a_D * target_C**b_D
        print(
            f"\nC = {target_C:.0e} FLOPs -> "
            f"预测 N_opt = {predicted_N:.4e} 参数, "
            f"预测 D_opt = {predicted_D:.4e} tokens"
        )

    output_dir = Path(__file__).parent.parent / "data"
    plot_scaling_law(
        C_values,
        N_opt_values,
        a_N,
        b_N,
        y_label="Optimal model size N_opt (parameters)",
        title="IsoFLOPs scaling law: model size vs compute",
        save_path=output_dir / "scaling_law_model_size.png",
    )
    plot_scaling_law(
        C_values,
        D_opt_values,
        a_D,
        b_D,
        y_label="Optimal dataset size D_opt (tokens)",
        title="IsoFLOPs scaling law: dataset size vs compute",
        save_path=output_dir / "scaling_law_dataset_size.png",
    )


if __name__ == "__main__":
    main()
