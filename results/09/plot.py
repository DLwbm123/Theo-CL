"""Render figures for experiments 09 and 10 from the public tables."""
from csv import DictReader
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
INK = "#18354a"
GRAY = "#43556a"
GREEN = "#006d68"
RED = "#b34826"
BLUE = "#46599b"


def setup():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
                   "Source Han Sans SC", "PingFang SC", "Songti SC", "SimHei"):
        if family in available:
            plt.rcParams.update({"font.family": ["DejaVu Sans", family],
                                 "font.size": 11, "axes.labelcolor": GRAY,
                                 "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK})
            return
    raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC")


def clean(ax, axis):
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.grid(axis=axis, color="#dce4e9", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)


def comparison():
    names = {"gpm": "GPM · 300", "path": "C300 · 路径累计", "scaled": "SGP · 300",
             "ridge": "A300 · 单步惩罚", "truncated": "B300 · 截断", "drift": "全样本逐层"}
    with (ROOT / "paired.csv").open() as file:
        rows = {r["right"]: r for r in DictReader(file)
                if r["left"] == "multi" and r["metric"] == "final_pct"}
    fig, ax = plt.subplots(figsize=(10, 4.45))
    fig.subplots_adjust(left=.23, right=.94, top=.8, bottom=.19)
    fig.text(.04, .90, "相同网络下，D300 的最终准确率比各对照高多少？",
             size=16, weight="bold")
    fig.text(.04, .821, "圆点为配对均值，横线为描述性 95% t 区间。每行使用相同的三个种子。", color=GRAY)
    clean(ax, "x")
    ax.axvline(0, color="#8194a0", linestyle="--", linewidth=1.1)
    for y, key in enumerate(names):
        row = rows[key]
        mu, lo, hi = (float(row[v]) for v in ("mean", "lower", "upper"))
        color = GREEN if mu > 0 else RED
        ax.plot([lo, hi], [y, y], color=color, lw=2)
        ax.plot(mu, y, "o", ms=8, color=color, mec="white", mew=1)
        ax.text(hi+.065, y, f"{mu:+.3f}", color=color, va="center")
    ax.set_yticks(range(6), list(names.values()))
    ax.set(xlim=(-1.1, 3.04), ylim=(5.55, -.55), xlabel="D300 减对照（百分点）")
    fig.savefig(ROOT / "effects.png", dpi=160)
    plt.close(fig)


def timing():
    with (ROOT / "trajectory.csv").open() as file:
        rows = list(DictReader(file))
    methods = (("multi", "不干预", GREEN, "o", "-"), ("shuffle", "窗口内打乱", BLUE, "^", "--"),
               ("cut", "定向移除", RED, "s", "-"))
    fig, axes = plt.subplots(1, 2, figsize=(12.35, 4.85))
    fig.subplots_adjust(left=.075, right=.975, bottom=.18, top=.76, wspace=.23)
    fig.text(.035, .91, "同样的移除次数，定向移除在第二项就出现更大的旧任务损失", size=16, weight="bold")
    stages = range(1, 11)
    for i, ax in enumerate(axes):
        clean(ax, "y")
        for m, label, color, marker, ls in methods:
            values = [mean(float(r["delta" if i == 0 else "accuracy_pct"]) for r in rows
                           if r["method"] == m and int(r["after"]) == j
                           and int(r["task"]) == (1 if i == 0 else j)) for j in stages]
            ax.plot(stages, values, label=label, color=color, linestyle=ls,
                    lw=2.2, marker=marker, ms=5)
        ax.set_xticks(stages)
        ax.set(xlabel="已完成任务数", xlim=(.8, 10.25))
    axes[0].set_ylabel("第一项训练交叉熵相对刚学完时的增量")
    axes[1].set_ylabel("当前项刚学完时的测试准确率（%）")
    axes[1].set_ylim(bottom=94)
    axes[0].set_ylim(-.04, 1.025)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="upper left", bbox_to_anchor=(.024, .885))
    fig.savefig(ROOT.parent / "10" / "timing.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    setup()
    comparison()
    timing()
