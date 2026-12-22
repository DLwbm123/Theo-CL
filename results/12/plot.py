"""Plot the training and retention contrast using public tables."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, GRAY = "#18364c", "#506577"
SERIES = [("base", "基础训练", "#007365", "o"),
          ("anchor", "固定锚点斜率", "#946318", "s"),
          ("mean", "平均保护", "#bb472c", "D"),
          ("worst", "最坏保护", "#435ca5", "^")]


def load(name):
    with (ROOT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
                            "Source Han Sans SC", "PingFang SC", "Songti SC", "SimHei")
                if f in fonts), None)
    if not cjk:
        raise RuntimeError("Install a CJK font")
    plt.rcParams.update({"font.family": ["DejaVu Sans", cjk], "text.color": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 11})
    seeds, stages = load("seeds"), load("checks")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.9, 4.95), gridspec_kw={"width_ratios": [1, 1.14]})
    fig.subplots_adjust(left=.122, bottom=.195, right=.953, top=.726, wspace=.20)
    fig.text(.03, .89, "新任务学后准确率相近，连续校正却让早期任务遗忘更多",
             weight="bold", fontsize=17)
    fig.text(.03, .81, "十项像素置换 MNIST    /    同一单头网络    /    每组 3 个配对种子的留出均值",
             color=GRAY, fontsize=11)
    for ax, title, grid in ((a, "十项平均准确率（%）", "x"), (b, "第一项准确率（%）", "y")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=grid, color="#dee6eb")
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
    for k, (arm, name, color, mark) in enumerate(SERIES):
        subset = [r for r in seeds if r["arm"] == arm]
        post, final = [mean(float(r[col]) for r in subset) for col in ("acquired_pct", "final_pct")]
        a.plot([final, post], [k, k], lw=2.8, color=color, alpha=.5)
        a.scatter(final, k, color=color, marker=mark, s=55, zorder=3)
        a.scatter(post, k, color="white", edgecolors=color, linewidth=1.7, s=57, zorder=3)
        a.text(final-.65, k, f"{final:.2f}", ha="right", va="center", color=color, fontsize=10.5)
        a.text(post+.64, k, f"{post:.2f}", ha="left", va="center", color=color, fontsize=10.5)
        y = [mean(float(r["first_pct"]) for r in stages if r["arm"]==arm and int(r["after"])==t)
             for t in range(1, 11)]
        b.plot(range(1, 11), y, lw=2, marker=mark, markersize=5.5, color=color, label=name)
        b.text(10.2, y[-1]+[0, 0, 2.5, -2.8][k], f"{y[-1]:.2f}", color=color, va="center", fontsize=10.5)
    a.set_yticks(range(4), [s[1] for s in SERIES])
    for tick, series in zip(a.get_yticklabels(), SERIES):
        tick.set_color(series[2])
    a.set_xticks([80, 85, 90, 95, 100])
    a.set(xlim=(77, 101.7), ylim=(3.45, -.47))
    b.set_xticks(range(1, 11))
    b.set_yticks([30, 50, 70, 90, 100])
    b.set(xlim=(.8, 11.4), ylim=(28, 101))
    a.set_xlabel("实心为最终成绩，空心为刚学完时的成绩", labelpad=11, color=GRAY)
    b.set_xlabel("已完成任务数", labelpad=11, color=GRAY)
    fig.savefig(ROOT/"evidence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
