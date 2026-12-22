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
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.45), gridspec_kw={"width_ratios":[1.15, 1]})
    fig.subplots_adjust(left=.067, bottom=.19, right=.962, top=.727, wspace=.27)
    fig.text(.027, .887, "最坏情况覆盖了代价变化，但没有降低旧任务损害",
             weight="bold", fontsize=16)
    fig.text(.027, .811, "十项像素置换 MNIST    /    三个配对种子    /    左图比较平均保护规则，右图只看自适应组的同一批位移",
             color=GRAY, fontsize=11)
    for ax, title in ((a, "留出交叉熵相对学完时的平均增量，越低越好"),
                      (b, "第十项结束后，平均代价与实际留出 KL")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax==a else "x", color="#dde6eb")
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, loc="left", fontsize=12, pad=13, weight="bold")
    rows = read("16","trajectory")+read("14","trajectory")
    violet = "#815098"
    for key, label, color, symbol in (("mean", "原均值", GREEN, "o"),
                                      ("iso", "同半径", BLUE, "s"),
                                      ("matched", "等值方向", violet, "D"),
                                      ("adaptive", "自适应", RED, "^")):
        v = [mean(float(r["change"]) for r in rows if r["arm"]==key
                  and int(r["after"])==t and int(r["task"])<t) for t in range(2,11)]
        a.plot(range(2,11), v, lw=2, color=color, marker=symbol, ms=5)
        a.text(10.25, v[-1], label, color=color, va="center", fontsize=10)
    a.set(xlim=(1.78,12.35), xticks=range(2,11), ylim=(0,.085), yticks=[0,.02,.04,.06,.08])
    a.set_xlabel("已完成任务数", color=GRAY, labelpad=9)
    diag = [r for r in read("16","coverage") if r["after"]=="10" and r["arm"]=="adaptive"]
    names = ["原二次代价", "替换输入矩", "留出 KL", "同半径代价", "最坏代价"]
    b.set_xscale("log")
    for i, (key, col) in enumerate(zip(("base", "held_input", "held_kl", "iso", "adaptive"),
                                       (GRAY, GREEN, INK, BLUE, RED))):
        v = mean(float(r[key]) for r in diag)
        b.plot([.03,v], [i,i], color=col, lw=5, alpha=.39, solid_capstyle="round")
        b.scatter([v], [i], color=col, s=62, zorder=4)
        b.text(v*1.14, i, f"{v:.4f}", color=col, va="center", size=10.5)
    b.set(ylim=(-.55,4.58), xlim=(.029,4.2))
    b.set_xticks([.03,.1,.3,1,3], ["0.03","0.1","0.3","1","3"])
    b.set_yticks(range(5), names)
    b.tick_params(axis="x", which="minor", bottom=False)
    b.set_xlabel("三个种子各九项的均值，对数刻度", color=GRAY, labelpad=9)
    fig.savefig(ROOT/"evidence.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
