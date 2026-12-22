"""Draw the two main contrasts from the public state-level data."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
TEAL, RUST = "#006d67", "#af4929"
INK, GRAY = "#16354b", "#506576"


def read(stem):
    with (ROOT/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    name = next((f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
                             "Source Han Sans SC", "PingFang SC", "Songti SC", "SimHei")
                 if f in fonts), None)
    if not name:
        raise RuntimeError("Install a CJK font")
    plt.rcParams.update({"font.family": ["DejaVu Sans", name], "text.color": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 11})
    seeds, audit = read("by_seed"), read("checks")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.7, 4.5), gridspec_kw={"width_ratios": [1, 1.13]})
    fig.subplots_adjust(left=.075, bottom=.18, right=.975, top=.75, wspace=.24)
    fig.text(.033, .90, "同一学习收益下，代理改善了选择，但两种任务权重选中了相同的更新",
             fontsize=16, weight="bold")
    for ax in (a, b):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e8")
        ax.tick_params(length=0, pad=6)
    a.set_title("最坏旧损失距候选最优值的差（×10⁻⁶）", loc="left", fontsize=12, pad=12)
    vals = []
    for rule in ("layer_max", "loss_max"):
        vals.append([float(r["max_regret"])*1e6 for r in seeds if r["rule"] == rule and r["split"] == "all"])
    x = [0, 1, 2]
    for j in x:
        a.plot([j, j], [v[j] for v in vals], lw=2, color="#bbcace")
    for v, color, sign, label, dy in zip(vals, (RUST, TEAL), ("o", "D"), ("层响应", "损失"), (16, -28)):
        a.scatter(x, v, color=color, s=54, marker=sign, label=label, zorder=3)
        for j, z in enumerate(v):
            a.text(j, z+dy, f"{z:.1f}", ha="center", color=color, fontsize=10)
    a.set_xticks(x, [f"种子 {j}" for j in x])
    a.set(xlim=(-.45, 2.45), ylim=(0, 450))
    a.legend(ncol=2, frameon=False, loc="upper right", fontsize=10)
    b.set_title("平均与最坏目标选出不同更新的状态数（共 120 个）", loc="left", fontsize=12, pad=12)
    group = [r for r in audit if int(r["task"]) >= 3]
    counts = [sum(1-int(r["loss_same"]) for r in group),
              sum(1-int(r["layer_same"]) for r in group),
              sum(int(r["old_optima_differ"]) for r in group)]
    b.bar(x, [120]*3, color="#ecf1f4", width=.62)
    b.bar(x, counts, width=.62, color=[TEAL, RUST, "#5067a2"])
    for j, v in enumerate(counts):
        b.text(j, v+4, str(v), ha="center", fontsize=14, weight="bold")
    b.set_xticks(x, ["损失代理", "层响应代理", "留出集事后最优"])
    b.set(ylim=(0, 123), yticks=(0, 30, 60, 90, 120))
    fig.text(.035, .035, "左图为每个种子的 45 个共同状态均值，越低越好。右图仅计至少有两个旧任务的状态。留出集的选择只用于事后比较。", fontsize=10, color=GRAY)
    fig.savefig(ROOT/"evidence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
