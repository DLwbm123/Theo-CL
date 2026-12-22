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
    fig,(a,b) = plt.subplots(1,2,figsize=(13.6,5.1),gridspec_kw={"width_ratios":[1,1.15]})
    fig.subplots_adjust(left=.121,right=.967,top=.705,bottom=.19,wspace=.39)
    fig.text(.034,.884,"等预测收益时，单步缩短没有带来全程节省",fontsize=17,weight="bold")
    fig.text(.034,.80,"十项 Permuted MNIST    /    3 个配对种子    /    四维等收益组相对二维组",fontsize=11,color=GRAY)
    sites,roll = read("19","branches"), read("19","boundaries")+read("18","boundaries")
    pairs = [r for r in read("19","pairs") if r["contrast"]=="target_minus_plane" and r["seed"]!="mean"]
    def length(source,arm,key):
        return mean(float(r[key]) for r in source if r["arm"]==arm)
    a.set_title("校正长度的相对变化",loc="left",pad=12)
    for i,(rows,key) in enumerate(((sites,"step"),(roll,"path"))):
        value = 100*(length(rows,"target",key)/length(rows,"plane",key)-1)
        col = GREEN if value<0 else RED
        a.barh(i,value,height=.35,color=col)
        a.text(value+(3 if value>0 else -3),i,f"{value:+.1f}%",va="center",
               ha="left" if value>0 else "right",color=col,fontsize=12)
    a.set(xlim=(-63,100),ylim=(1.53,-.53),yticks=[0,1],yticklabels=["同一起点\n单步均值","独立轨迹\n全程总长"])
    a.set_xlabel("相对二维组的百分比变化",color=GRAY,labelpad=10)
    b.set_title("学后损失升高，抵消了遗忘量的下降",loc="left",pad=12)
    for i,(key,col) in enumerate((("acquired_loss",RED),("mean_damage",GREEN),("old_loss",RED))):
        xs = [float(r[key])*1000 for r in pairs]
        val = mean(xs)
        b.plot([0,val],[i,i],c=col,lw=2.3)
        b.scatter(xs,[i-.12,i,i+.12],s=29,c="white",edgecolors=col,zorder=3)
        b.scatter([val],[i],s=43,marker="D",c=col,zorder=4)
        b.text(val+(1. if val>0 else -.85),i,f"{val:+.2f}",va="center",ha="left" if val>0 else "right",color=col)
    b.set(xticks=[-8,-4,0,4,8],xlim=(-9,9.25),ylim=(2.52,-.52),yticks=range(3),yticklabels=["学后损失","损失增量","最终损失"])
    b.set_xlabel("旧任务交叉熵差值 × 1,000    空心圆为种子，菱形为均值",color=GRAY,labelpad=10)
    for ax in a,b:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.axvline(0,color="#869eab",lw=1,zorder=0)
        ax.grid(axis="x",color="#e7edf0")
        ax.tick_params(length=0,pad=7)
    fig.savefig(ROOT/"evidence.png",dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
