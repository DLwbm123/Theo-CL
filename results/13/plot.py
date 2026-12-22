"""Plot the timing and accumulation of actual changes on the old task."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, GRAY = "#18364c", "#506577"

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
    data = load("blocks")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.15), gridspec_kw={"width_ratios": [1, 1.23]})
    fig.subplots_adjust(left=.075, right=.955, bottom=.18, top=.72, wspace=.22)
    fig.text(.023, .89, "原方案只在最初几次校正中保护了旧任务", weight="bold", fontsize=17)
    fig.text(.023, .807, "任务 2    /    第一项留出交叉熵变化    /    正值表示受损，仅计校正的即时影响",
             color=GRAY, fontsize=11)
    for ax, title in ((a, "原方案前 25 次校正的单次变化（×10⁻³）"),
                      (b, "全程累计变化，三个种子等权平均")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ecee")
        ax.axhline(0, color="#85949a", lw=1.2)
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
    for s, color, marker in ((0, "#805899", "s"), (1, "#286c95", "o"), (2, "#b76221", "^")):
        curve = [1000*float(r["correction"]) for r in data
                 if r["arm"]=="sample" and int(r["seed"])==s and int(r["block"])<=25]
        a.plot(range(1, 26), curve, marker=marker, color=color, markersize=4, lw=1.55, label=f"种子 {s}")
    a.set(xticks=(1, 5, 10, 15, 20, 25), ylim=(-1.85, .62), xlim=(.6, 25.5))
    a.legend(loc="lower right", fontsize=10, frameon=False)
    a.set_xlabel("校正序号", color=GRAY, labelpad=9)
    for arm, k, label, color in (("full", "correction", "全量梯度", "#805198"),
                                  ("sample", "correction", "原方案", "#b34221"),
                                  ("center", "correction", "无一次项", "#007568"),
                                  ("sample", "proxy", "原方案预测", "#607180")):
        values = [0.]*271
        for row in data:
            if row["arm"]==arm:
                values[int(row["block"])] += float(row[k])/3
        for i in range(1, len(values)):
            values[i] += values[i-1]
        b.plot(range(271), values, lw=2.2, ls="--" if k=="proxy" else "-", color=color)
        b.text(280, values[-1], f"{label}\n{values[-1]:+.4f}", va="center", color=color, fontsize=10)
    b.set(xticks=(0, 54, 108, 162, 216, 270), ylim=(-.347, .30), xlim=(-3, 378))
    b.set_xlabel("区块序号，每轮 54 个区块", color=GRAY, labelpad=9)
    fig.savefig(ROOT/"evidence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
