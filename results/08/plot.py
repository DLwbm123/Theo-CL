"""Draw the stage means from the public tables. Needs matplotlib and a CJK font."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

HERE = Path(__file__).resolve().parent
STYLES = (
    ("08", "joint", "逐层约束 + 自适应信赖域", "#006c65", "o", "-"),
    ("08", "drift", "仅逐层约束", "#b35c17", "s", "--"),
    ("06", "gpm", "GPM", "#455898", "^", "-."),
)


def series(group, method):
    def read(key):
        with (HERE.parent/group/(key+".csv")).open(encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r["method"] == method]

    tasks, stages = read("trajectory"), read("stages")
    acc, loss = [], []
    for t in range(1, 11):
        scores = [float(r["accuracy_pct"]) for r in tasks if int(r["after"]) == t]
        assert len(scores) == 3*t
        acc.append(mean(scores))
        if t > 1:
            old = [float(r["old_sum"])/(t-1) for r in stages if int(r["after"]) == t]
            assert len(old) == 3
            loss.append(mean(old))
    return acc, loss


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    choices = ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
               "Source Han Sans SC", "PingFang SC", "Songti SC", "SimHei")
    cjk = next((f for f in choices if f in fonts), None)
    if not cjk:
        raise RuntimeError("Install Noto Sans CJK SC or another supported Chinese font")
    ink, muted = "#162b3e", "#45576b"
    plt.rcParams.update({"font.family": ["DejaVu Sans", cjk], "font.size": 11,
                         "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "text.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.95))
    fig.subplots_adjust(left=.062, right=.978, bottom=.17, top=.725, wspace=.21)
    for ax, title, ticks in zip(axes, ("已见任务的平均测试准确率（%）", "每个旧任务的平均训练交叉熵增量"),
                                (range(1, 11), range(2, 11))):
        ax.set_title(title, loc="left", pad=14, color=ink, fontsize=14)
        ax.set_xticks(list(ticks))
        ax.set_xlim(ticks[0]-.14, 10.16)
        ax.set_xlabel("已完成的任务数", labelpad=9)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce3eb", linewidth=.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks([93, 94, 95, 96, 97, 98])
    axes[0].set_ylim(93, 98)
    axes[1].set_yticks([0, .025, .05, .075, .1, .125, .15])
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[1].set_ylim(0, .15)
    axes[1].axhline(.05, linestyle=(0,(3,3)), color="#78828d", lw=1.3)
    handles = []
    for group, method, label, color, marker, style in STYLES:
        acc, loss = series(group, method)
        for ax, y in zip(axes, (acc, loss)):
            line, = ax.plot(range(11-len(y), 11), y, color=color, label=label,
                            marker=marker, linestyle=style, markersize=6, linewidth=2.3,
                            markeredgecolor="white", markeredgewidth=.85)
        handles.append(line)
    handles.append(Line2D([0], [0], color="#78828d", linestyle=(0,(3,3)),
                          lw=1.3, label="交叉熵参照值 0.05"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99),
               frameon=False, ncol=4, handlelength=3.6, columnspacing=2.5)
    fig.savefig(HERE/"progress.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
