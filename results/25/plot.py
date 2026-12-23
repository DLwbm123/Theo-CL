"""Recreate the matched performance plot from published seed-level accuracies."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent
ARMS = ["turn","joint2","ridge","scaled","gpm"]
LABELS = ["双批转向","双批参考","A300","SGP 适配","GPM"]


def main():
    with (D/"matched.csv").open() as f:
        data=list(csv.DictReader(f))
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":next(f for f in
        ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC","Songti SC","Arial Unicode MS")
        if f in fonts),"font.size":11,"axes.unicode_minus":False,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
        "axes.titlepad":14,"axes.labelpad":10})
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={"width_ratios":[1.75,1]})
    fig.subplots_adjust(left=.13,right=.95,bottom=.2,top=.83,wspace=.23)
    green, blue, ink = "#00766b","#446e9d","#1d354a"
    for i, arm in enumerate(ARMS):
        rows = [r for r in data if r["arm"]==arm]
        lhs, rhs = [mean(float(r[k]) for r in rows) for k in ("final_pct","acquired_pct")]
        a.hlines(i,lhs,rhs,lw=2,color="#b5c5d1")
        for val,c,align,d in ((lhs,green,"right",-.10),(rhs,blue,"left",.10)):
            a.scatter(val,i,s=64,color=c,zorder=3)
            a.text(val+d,i,f"{val:.3f}",color=c,ha=align,va="center",fontsize=10)
        delta = [float(r["forgetting_pp"]) for r in rows]
        b.scatter(delta,[i]*5,color="#9aabba",s=28,alpha=.8)
        b.scatter(mean(delta),i,s=55,marker="D",color=green if i==0 else ink,zorder=4)
        b.text(max(delta)+.14,i,f"{mean(delta):.2f}",color=ink,va="center",fontsize=10)
    a.set_xlim(min(float(r["final_pct"]) for r in data if r["arm"] in ARMS)-.53,97.99)
    a.set_yticks(range(5),LABELS)
    a.set_title("学后与最终平均准确率（%）",loc="left",color=ink)
    b.set_xlim(0,max(float(r["forgetting_pp"]) for r in data if r["arm"] in ARMS)+1.1)
    b.set_yticks([])
    b.set_title("前九项平均遗忘（百分点）",loc="left",color=ink)
    for ax in (a,b):
        ax.set_ylim(4.55,-.55)
        ax.tick_params(length=0,pad=9,labelcolor=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e6ebee",lw=.9)
    for ax,items in ((a,[(green,"o","最终"),(blue,"o","刚学完")]),
                     (b,[("#9aabba","o","单个种子"),(ink,"D","均值")])):
        handles=[Line2D([],[],color=c,lw=0,marker=m,markersize=7,label=s) for c,m,s in items]
        ax.legend(handles=handles,frameon=False,ncol=2,loc="upper center",
                  bbox_to_anchor=(.49,-.16),handletextpad=.2)
    fig.savefig(D/"evidence.png",dpi=155,bbox_inches="tight",pad_inches=.22)


if __name__=="__main__":
    main()
