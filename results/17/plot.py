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
    fig, (a,b) = plt.subplots(1,2, figsize=(13.3,5.15), gridspec_kw={"width_ratios":[1,1.08]})
    fig.subplots_adjust(left=.065, bottom=.19, right=.963, top=.699, wspace=.24)
    fig.text(.025,.884,"删行校准改善了响应估计，旧任务损害没有稳定下降",fontsize=16,weight="bold")
    fig.text(.025,.8,"十项像素置换 MNIST    /    逐种子比较最小改动组与原预测均值组    /    两图都以较低值为优",
             fontsize=11,color=GRAY)
    for ax, title in zip((a,b), ("第一层过滤后响应的平均绝对相对误差（%）",
                                   "最终旧交叉熵平均增量相对原均值组的变化")):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ec")
        ax.tick_params(length=0,pad=5)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=14)
    cal = [r for r in read("17","calibration") if r["layer"]=="1" and r["arm"]=="response"]
    for i,(key,name,col) in enumerate((("original_mare","原估计",BLUE),("corrected_mare","删行估计",GREEN))):
        values = [100*float(r[key]) for r in cal]
        centers = [s+.34*(i-.5) for s in range(3)]
        a.bar(centers,values,width=.28,color=col,label=name)
        for x,v in zip(centers,values):
            a.text(x,v+1.3,f"{v:.2f}",ha="center",color=col,fontsize=10)
    a.set(ylim=(0,49),yticks=range(0,41,10))
    a.set_xticks(range(3),["种子 0","种子 1","种子 2"])
    a.legend(ncol=2,loc="upper right",frameon=False,fontsize=10,bbox_to_anchor=(1.04,1.05))
    a.set_xlabel("每个种子包含九个旧任务锚点",color=GRAY,labelpad=9)
    pairs = [r for r in read("17","pairs") if r["contrast"]=="response_minus_mean"]
    b.axhline(0,color=INK,lw=1.15)
    for k,r in enumerate(pairs):
        val = float(r["mean_damage"])
        col = INK if k==3 else (RED if val>0 else GREEN)
        b.bar(k,val,color=col,width=.53)
        b.text(k,val+(.00012 if val>0 else -.00012),f"{val:+.6f}",color=col,fontsize=10,
               ha="center",va="bottom" if val>0 else "top")
    b.set(ylim=(-.0012,.00263),yticks=[-.001,0,.001,.002],xlim=(-.5,3.5))
    b.set_xticks(range(4),["种子 0","种子 1","种子 2","均值"])
    b.set_xlabel("最小改动组减去实验 14 原均值组，单位为 nat",color=GRAY,labelpad=9)
    fig.savefig(ROOT/"evidence.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
