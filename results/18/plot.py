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
    fig, (a,b) = plt.subplots(1,2, figsize=(13.6,5.7), gridspec_kw={"width_ratios":[1,1.08]})
    fig.subplots_adjust(left=.092, bottom=.175, right=.97, top=.72, wspace=.32)
    fig.text(.025,.888,"历史曲率帮助选择步长和方向，加入当前曲率的额外收益很小",fontsize=16,weight="bold")
    fig.text(.025,.81,"十项像素置换 MNIST    /    每个种子对前九项取平均    /    右图分解学后起点和最终损失，均以 nat 为单位",
             fontsize=11,color=GRAY)
    for ax, title in zip((a,b), ("三个种子的旧任务交叉熵增量，越低越好",
                                   "旧任务刚学完和十项结束后的交叉熵")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe7ec")
        ax.tick_params(length=0,pad=6)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=14)
    rows = read("18","seeds")+read("14","seeds")
    keys = ("mean","cap","ray","plane","curved","small")
    labels = ["原均值","固定大步","一维","二维","加当前曲率","旧半径二阶"]
    for i,k in enumerate(keys):
        data = [r for r in rows if r["arm"]==k]
        vals = [float(r["mean_damage"]) for r in data]
        assert len(vals)==3
        center = mean(vals)
        col = GREEN if k in ("plane","curved") else GRAY
        a.plot([min(vals),max(vals)],[i,i], lw=2, color=col, alpha=.5)
        a.scatter(vals,[i]*3, facecolor="white", edgecolor=col, lw=1.6, s=48,zorder=3)
        a.scatter([center],[i],marker="D",color=col,s=38,zorder=4)
        a.text(.0454,i,f"{center:.5f}",va="center",color=col,fontsize=10)
        start,end = [mean(float(r[f]) for r in data) for f in ("acquired_loss","old_loss")]
        b.plot([start,end],[i,i],c="#bbc9d0",lw=2.7,zorder=2)
        for x,c,align,pad in ((start,BLUE,"right",-.0018),(end,GREEN,"left",.0018)):
            b.scatter([x],[i],color=c,s=48,zorder=3)
            b.text(x+pad,i,f"{x:.4f}",ha=align,va="center",color=c,fontsize=10)
    for ax in (a,b):
        ax.set_ylim(5.55,-.55)
        ax.set_yticks(range(len(keys)),labels)
    a.set_xlim(.028,.050)
    a.set_xticks([.030,.035,.040,.045])
    a.set_xlabel("空心圆表示单个种子，菱形和数字表示均值",color=GRAY,labelpad=10)
    b.set_xlim(.080,.150)
    b.set_xticks([.09,.10,.11,.12,.13,.14])
    b.set_xlabel("蓝点为学后损失，绿点为最终损失，线段为增量",color=GRAY,labelpad=10)
    fig.savefig(ROOT/"evidence.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
