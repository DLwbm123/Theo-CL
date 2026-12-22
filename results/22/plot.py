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
    fig,(a,b) = plt.subplots(1,2,figsize=(13.8,5.85),gridspec_kw={"width_ratios":[1,1.03]})
    fig.subplots_adjust(left=.127,right=.965,top=.705,bottom=.175,wspace=.27)
    fig.text(.033,.90,"双批约束改善首块留出损失，单加方向的最终准确率更高",fontsize=17,weight="bold")
    fig.text(.033,.819,"十项 Permuted MNIST    /    左图固定校正起点    /    右图比较独立训练后的十项平均准确率",
             fontsize=11,color=GRAY)
    local = read("22","local")
    pairs = read("22","pairs")
    a.set_title("每项第一块的当前留出交叉熵变化 ↓",loc="left",pad=14)
    b.set_title("相对原二维组的最终准确率差 ↑",loc="left",pad=14)
    keys = ("plane","gate2","extra2","cone2","equal2","joint2","joint4")
    labels = ["原二维","只验收","只加方向","原空间约束","两批相等","联合约束","四维联合"]
    for i,key in enumerate(keys):
        color = {"joint2":GREEN,"extra2":BLUE}.get(key,"#738796")
        val = mean(float(r["current_change"])*1000 for r in local
                   if r["section"]=="first" and r["arm"]==key)
        a.barh(i,val,color=color,height=.43)
        a.text(val+.055,i,f"{val:+.3f}",va="center",color=color,fontsize=10.5)
        if key=="plane":
            b.text(.008,i,"参照",va="center",color=GRAY,fontsize=10)
            continue
        xs = [float(r["final_pct"]) for r in pairs if r["contrast"]==key+"_minus_plane" and r["seed"]!="mean"]
        center = mean(xs)
        b.plot([min(xs),max(xs)],[i,i],c="#b8c6d0",lw=1.8)
        b.scatter(xs,[i-.085,i+.085,i],s=32,c="white",edgecolors=color,zorder=3)
        b.scatter([center],[i],s=42,marker="D",c=color,zorder=4)
        b.text(center,i-.285,f"{center:+.3f}",ha="center",va="center",color=color,fontsize=10.5)
    a.set(xlim=(-.18,2.55),xticks=[0,.5,1.,1.5,2.],yticks=range(len(keys)),yticklabels=labels)
    b.set(xlim=(-.24,.155),xticks=[-.2,-.1,0,.1],yticks=[])
    a.set_xlabel("交叉熵变化 × 1,000    三个种子共 27 个起点",color=GRAY,labelpad=11)
    b.set_xlabel("百分点    空心圆为种子，菱形为均值",color=GRAY,labelpad=11)
    for ax in a,b:
        ax.set_ylim(len(keys)-.4,-.58)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e7edf0")
        ax.axvline(0,color="#8194a3",lw=1,zorder=0)
        ax.tick_params(length=0,pad=7)
    fig.savefig(ROOT/"evidence.png",dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    main()
