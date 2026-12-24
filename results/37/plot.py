"""Regenerate the two matched comparisons from the released scalar tables."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

D = Path(__file__).resolve().parent
TEAL,BLUE,GRAY,INK,GRID = "#007C75","#335F9F","#526575","#162D40","#DDE7ED"


def read(name):
    with (D/(name+".csv")).open() as f:
        return [{k:v if k in ("left","right","arm") else float(v) if v else None
                 for k,v in row.items()} for row in csv.DictReader(f)]


def average(rows,key):
    return mean(mean(r[key] for r in rows if r["seed"]==s) for s in range(23,28))


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC",
                          "Source Han Sans SC","Songti SC","SimHei") if s in fonts),None)
    if not cn:
        raise RuntimeError("A Simplified Chinese font is required")
    plt.rcParams.update({"font.family":["DejaVu Sans",cn],"font.size":10.5,"text.color":INK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.labelcolor":GRAY,"axes.titlecolor":INK})
    pairs = [r for r in read("pairs") if r["left"]=="C" and r["right"]=="S"]
    pairs.sort(key=lambda r:r["seed"])
    assert len(pairs)==5
    matched = read("matched")
    endpoints = [r for r in read("paths") if r["arm"]=="C" and r["level"]==1]
    fig,(a,b) = plt.subplots(1,2,figsize=(13.3,5.8))
    fig.subplots_adjust(top=.72,left=.067,right=.97,bottom=.265,wspace=.32)
    fig.text(.045,.905,"匹配新任务学习收益后，双批校正还能减少旧损失吗？",size=17,weight="bold")
    fig.text(.045,.822,"Split CIFAR-100    /    同一五层 AlexNet    /    10 项任务    /    5 个新种子    /    C 为固定存储双批校正",color=GRAY)
    a.set_title("A   完整训练中 C 相对 SGP 的准确率差",loc="left",weight="bold",size=12.5,pad=14)
    b.set_title("B   由同一起点出发的旧任务损失变化",loc="left",weight="bold",size=12.5,pad=14)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,lw=.8)
        ax.axhline(0,color=GRAY,lw=.85)
    for key,c,shift,label in (("acquired_pct",BLUE,-.17,"学后差"),("retention_pp",TEAL,.17,"保留贡献差")):
        vals = [r[key] for r in pairs]
        a.bar([i+shift for i in range(6)],vals+[mean(vals)],width=.29,label=label,color=c)
    final = [r["final_pct"] for r in pairs]
    a.scatter(range(6),final+[mean(final)],marker="D",s=40,color=INK,edgecolors="white",lw=.7,zorder=4,label="最终差")
    a.set(xticks=range(6),xticklabels=["23","24","25","26","27","均值"],ylim=(-.61,1.22),
          xlabel="种子",ylabel="百分点")
    a.axvline(4.5,color=GRAY,ls=":",lw=.9)
    a.legend(frameon=False,loc="upper left",ncol=3,handlelength=1.1,columnspacing=1.2,fontsize=9.7)
    a.text(5.,.62,f"{mean(final):+.2f}",ha="center",size=9.5,color=INK)
    for side,alpha,c,shift,label in (("baseline_change",0.,BLUE,-.12,"B  关闭校正"),("corrected_change",1.,TEAL,.12,"C  开启校正")):
        vals = [average([r for r in matched if r["level"]==s],side) for s in (.5,1.,1.25)]
        vals.append(mean(r["endpoint_old_ce"]-r["prior_ce"] for r in endpoints if r["alpha"]==alpha))
        xx = [j+shift for j in range(4)]
        for x,y in zip(xx,vals):
            b.plot([x,x],[0,y*1000],color=c,lw=2.)
        b.scatter(xx,[v*1000 for v in vals],color=c,s=44,label=label)
    b.axvline(2.5,color=GRAY,ls=":",lw=.9)
    b.set(xticks=range(4),xticklabels=["0.50","1.00","1.25","各自终点"],
          xlim=(-.4,3.48),ylim=(-13.5,9.3),yticks=[-12,-8,-4,0,4,8],
          xlabel="新任务验证交叉熵下降门槛（nat）",ylabel="旧验证交叉熵变化 × 1,000")
    b.legend(frameon=False,loc="upper left",ncol=2,handlelength=1.0,columnspacing=1.2,fontsize=9.6)
    b.text(3.03,6.3,"+6.82",color=BLUE,size=9.6)
    b.text(3.12,-7.55,"−5.78",ha="center",color=TEAL,size=9.6)
    fig.text(.049,.095,"A 的最终差等于学后差加上保留贡献差，正值表示 C 较高。B 的负值表示旧损失降低，前三组在插值模型上匹配实际新收益。",size=9.8,color=GRAY)
    fig.text(.049,.045,"各自终点由当前任务验证损失选出，新收益不相等。B 仅在本项关闭校正，不会改变 C 的后续训练。",size=9.8,color=GRAY)
    fig.savefig(D/"evidence.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()
