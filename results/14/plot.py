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
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.3, 5.05), gridspec_kw={"width_ratios": [1, 1.11]})
    fig.subplots_adjust(left=.11, bottom=.19, right=.968, top=.728, wspace=.22)
    fig.text(.027, .897, "平均保护的最终准确率最高，累计保护把代理代价拉平后仍有损失差异",
             weight="bold", fontsize=16)
    fig.text(.027, .816, "十项像素置换 MNIST    /    相同的单头网络与统计样本    /    留出评价",
             fontsize=11, color=GRAY)
    for ax, title, axis in ((a, "最终十项平均准确率（%）", "x"),
                            (b, "累计最坏保护 · 种子 0 · 第十项结束后", "y")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e1e8ed")
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, loc="left", fontsize=12, pad=13, weight="bold")
    seeds = read("14", "seeds")+[r for r in read("12", "seeds") if r["arm"]=="base"]
    rules = (("base", "基础训练"), ("layer", "层响应均值"), ("mean", "预测均值"),
             ("local", "单步最坏"), ("total", "累计最坏"))
    for k, (arm, name) in enumerate(rules):
        z = [float(s["final_pct"]) for s in seeds if s["arm"]==arm]
        col = GREEN if arm=="mean" else INK if arm=="base" else BLUE
        a.plot([min(z), max(z)], [k, k], lw=1.4, color=col)
        a.scatter(z, [k]*3, s=30, color="white", edgecolor=col, lw=1.1, zorder=3)
        a.scatter(mean(z), k, color=col, marker="D", s=52, zorder=4)
        a.text(max(z)+.036, k, f"{mean(z):.3f}", color=col, va="center", fontsize=10.5)
    a.set_yticks(range(5), [name for _, name in rules])
    a.set_xticks([95.2, 95.4, 95.6, 95.8, 96])
    a.set(xlim=(95.145, 96.24), ylim=(4.55, -.58))
    a.set_xlabel("圆点为单个种子，菱形为均值", labelpad=10, color=GRAY)
    example = [r for r in read("14", "trajectory")
               if r["arm"]=="total" and r["seed"]=="0" and r["after"]=="10" and int(r["task"])<10]
    example.sort(key=lambda r: int(r["task"]))
    for key, label, col, marker in (("held_kl", "留出 KL", BLUE, "o"),
                                    ("change", "交叉熵增量", RED, "^"),
                                    ("proxy", "累计代理", GREEN, "s")):
        b.plot(range(1, 10), [float(r[key]) for r in example], color=col, marker=marker,
               markersize=5.4, label=label, lw=2)
    b.set_xticks(range(1, 10))
    b.set(ylim=(0, .084), xlim=(.8, 9.2))
    b.legend(loc="upper right", frameon=False, fontsize=9.5, ncol=3, handlelength=1.4, columnspacing=1)
    b.set_xlabel("旧任务编号", labelpad=10, color=GRAY)
    fig.savefig(ROOT/"evidence.png", dpi=148)
    plt.close(fig)


if __name__ == "__main__":
    main()
