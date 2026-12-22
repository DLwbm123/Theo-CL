"""Recreate both panels from the scalar records."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, GRAY, GREEN, RED, BLUE = "#16354b", "#526476", "#006e63", "#b54225", "#4668a9"


def read(folder, stem):
    with (ROOT.parent/folder/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    face = next((f for f in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
                              "Source Han Sans SC", "PingFang SC", "Songti SC", "SimHei")
                 if f in fonts), None)
    if not face:
        raise RuntimeError("Install a CJK font")
    plt.rcParams.update({"font.family": ["DejaVu Sans", face], "text.color": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 11})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1, 1.18]})
    fig.subplots_adjust(left=.08, bottom=.19, right=.966, top=.725, wspace=.205)
    fig.text(.03, .886, "拆开 300 张统计样本后，逐组保护未能稳定降低最坏旧损害",
             weight="bold", fontsize=16)
    fig.text(.03, .807, "十项像素置换 MNIST    /    左图按种子比较，右图按三个种子等权平均",
             color=GRAY, fontsize=11)
    for ax, title in ((a, "最终最大旧交叉熵增量，越低越好"),
                      (b, "合并估计时，留出 KL 与代理的差")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6eb")
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
    seeds = read("15", "seeds")
    curves = read("15", "breakdown")
    for k, (arm, label, col, marker) in enumerate((("shared", "合并估计", GREEN, "s"),
                                                   ("pair", "两半均值", BLUE, "o"),
                                                   ("guard", "两半最大", RED, "^"))):
        values = [float(r["worst_damage"]) for r in seeds if r["arm"]==arm]
        x = [s+.19*(k-1) for s in range(3)]
        a.scatter(x, values, color=col, marker=marker, s=53, label=label, zorder=3)
        for i, val in enumerate(values):
            a.plot([x[i],x[i]], [.060, val], c=col, lw=2.5, alpha=.38)
    a.set_xticks(range(3), ["种子 0","种子 1","种子 2"])
    a.set(ylim=(.060, .0825), yticks=[.060,.065,.070,.075,.080], xlim=(-.52, 2.52))
    a.legend(loc="upper right", ncol=3, fontsize=10, columnspacing=1.1, frameon=False, handletextpad=.3)
    a.set_xlabel("同一列中的三组共享模型起点及训练次序", color=GRAY, labelpad=10)
    for col, text, color, marker in (("diff", "净低估", INK, "o"),
                                      ("unused_minus_used", "未用与已用样本差", RED, "s"),
                                      ("finite", "有限位移项", BLUE, "^"),
                                      ("cross", "跨层项", GREEN, "D")):
        values = [mean(float(r[col]) for r in curves if r["arm"]=="shared" and int(r["after"])==j)
                  for j in range(2,11)]
        b.plot(range(2,11), values, color=color, marker=marker, markersize=5.2, lw=2)
        b.text(10.18, values[-1], text, fontsize=10, va="center", color=color)
    b.set(ylim=(-.0019, .0315), xlim=(1.76,13.35), xticks=range(2,11),
          yticks=[0,.005,.01,.015,.02,.025,.03])
    b.set_xlabel("已完成任务数，图中仅列部分分解项", color=GRAY, labelpad=10)
    fig.savefig(ROOT/"evidence.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
