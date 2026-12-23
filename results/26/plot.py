"""Plot all paired runs after the last seed has been locked and audited."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

D = Path(__file__).resolve().parent
ARMS = ("turn","joint2","ridge","sgp05","sgp","gpm","sgd")
NAMES = ("双批转向","双批参考","单步滤波","SGP 0.05","SGP 0.01","GPM","SGD")
COLORS = ("#00665c","#3166a2","#667988","#a55d19","#86478d","#b44037","#657749")


def read(stem):
    with (D/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":next(f for f in
        ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC","Songti SC","Arial Unicode MS")
        if f in fonts),"font.size":10,"axes.unicode_minus":False,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
        "axes.titlepad":14,"axes.labelpad":10})
    summary = {r["arm"]:r for r in read("summary")}
    trajectory = read("trajectory")
    scores = read("seeds")
    assert len(trajectory)==1365 and len(scores)==21 and len(summary)==7
    ink = "#163148"
    fig,(a,b)=plt.subplots(1,2,figsize=(12.8,4.9),gridspec_kw={"width_ratios":[1.3,1]})
    fig.subplots_adjust(left=.065,right=.94,top=.82,bottom=.25,wspace=.36)
    final = [float(r["final_pct"]) for r in scores]
    width = max(1.,max(final)-min(final))
    for i,(arm,name,c) in enumerate(zip(ARMS,NAMES,COLORS)):
        stages=[]
        for t in range(1,11):
            group=[float(r["accuracy_pct"]) for r in trajectory
                   if r["arm"]==arm and int(r["after"])==t and int(r["task"])<=t]
            assert len(group)==3*t
            stages.append(mean(group))
        assert abs(stages[-1]-float(summary[arm]["final_pct"]))<1e-8
        a.plot(range(1,11),stages,label=name,color=c,lw=2.7 if i==0 else 1.4,
               ls="--" if i in (1,4,6) else "-",marker="o" if i==0 else None,zorder=10-i)
        vals=[float(r["final_pct"]) for r in scores if r["arm"]==arm]
        b.hlines(i,min(vals),max(vals),color=c,alpha=.7)
        b.scatter(vals,[i]*3,s=24,marker="o",color=c,alpha=.65)
        b.scatter(mean(vals),i,marker="D",s=54,color=c)
        b.text(max(vals)+width*.038,i,f"{mean(vals):.2f}",color=ink,va="center")
    a.set_title("截至各阶段的已学任务平均准确率（%）",loc="left",color=ink)
    a.set_xticks(range(1,11))
    a.set_xlabel("完成的任务数")
    a.grid(axis="y",color="#e6ebee",lw=.9)
    a.legend(ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.19),columnspacing=1.2)
    b.set_title("最终准确率（%）",loc="left",color=ink)
    b.set_xlim(min(final)-.06*width,max(final)+.24*width)
    b.set_yticks(range(len(NAMES)),NAMES)
    b.set_ylim(len(NAMES)-.5,-.5)
    b.grid(axis="x",color="#e6ebee",lw=.9)
    b.set_xlabel("圆点为种子，菱形为均值")
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7,labelcolor=ink)
    fig.savefig(D/"evidence.png",dpi=180,bbox_inches="tight",pad_inches=.22)


if __name__=="__main__":
    main()
