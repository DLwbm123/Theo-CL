"""Recreate both panels from the scalar records."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, GRAY, GREEN, RED, BLUE = "#16354b", "#526476", "#006e63", "#b54225", "#4668a9"


def read(stem):
    with (ROOT/(stem+".csv")).open() as f:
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
    fig,(a,b) = plt.subplots(1,2,figsize=(13.9,6.05),gridspec_kw={"width_ratios":[1,1.06]})
    fig.subplots_adjust(left=.125,right=.955,top=.705,bottom=.166,wspace=.26)
    fig.text(.034,.898,"历史曲率方向更能保留旧任务，但五次学后准确率都下降",fontsize=17.8,weight="bold")
    fig.text(.034,.817,"实验 23    同一二维组作参照，左图比较同一模型上的单步变化，右图比较完整训练轨迹。",color=GRAY,fontsize=12)
    labels = ["第二批方向","双批约束","历史曲率","随机方向","打乱标签"]
    keys = ["extra2","joint2","krylov3","random3","shuffle3"]
    sites,results = read("contrasts"),read("pairs")
    offsets = [-.16,-.08,0,.08,.16]
    for i,arm in enumerate(keys):
        name = arm+"_minus_plane"
        common = [r for r in sites if r["contrast"]==name and r["section"]=="all"
                  and r["subset"]=="all"]
        for feat,color,dy,tag in [("old_better",GREEN,.155,"旧任务"),("new_better",BLUE,-.155,"当前任务")]:
            n = sum(int(r[feat]) for r in common)
            a.barh(i+dy,n,height=.245,color=color,label=tag if i==0 else None)
            a.text(n+4,i+dy,str(n),ha="left",va="center",fontsize=10.8,color=color)
        values = [float(r["acquired_pct"]) for r in results if r["contrast"]==name and r["seed"]!="mean"]
        center = mean(values)
        color = RED if center<0 else GREEN
        b.plot([min(values),max(values)],[i,i],c="#b9c8d1",lw=1.6)
        b.scatter(values,[i+j for j in offsets],s=35,facecolors="white",edgecolors=color,linewidths=1.2,zorder=3)
        b.scatter([center],[i],s=58,marker="D",c=color,zorder=4)
        b.text(center,i+.272,f"{center:+.3f}",ha="center",va="center",color=color,fontsize=11)
    a.set(xlim=(0,225),xticks=[0,45,90,135,180,225],yticks=range(5),yticklabels=labels)
    b.set(xlim=(-.129,.104),xticks=[-.12,-.08,-.04,0,.04,.08],yticks=[])
    a.legend(loc="lower left",bbox_to_anchor=(-.015,.988),ncol=2,frameon=False,fontsize=11.3)
    a.set_xlabel("留出交叉熵更低的次数    共 225 个起点",color=GRAY,labelpad=12)
    b.set_xlabel("学后准确率差（百分点）",color=GRAY,labelpad=12)
    b.set_title("空心圆为单个种子，菱形为五个种子的均值",loc="left",color=GRAY,pad=11,fontsize=11)
    for ax in a,b:
        ax.set_ylim(-.56,4.565)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e5edf2")
        ax.axvline(0,color="#829baa",lw=1,zorder=0)
        ax.tick_params(length=0,pad=7)
    fig.savefig(ROOT/"evidence.png",dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    main()
