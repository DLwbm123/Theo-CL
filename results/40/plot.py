"""Figure from the audited fixed-level and decomposition tables (matplotlib, CJK font)."""
from pathlib import Path
import csv
import runpy
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent
R = runpy.run_path(str(D/"review.py"))
SEEDS = R["SEEDS"]
INK,GRAY,TEAL,ORANGE,BLUE = "#182F41","#50677A","#007C75","#C05024","#325D9F"


def rows(name):
    with (D/(name+".csv")).open() as src:
        return [{k:v if k in ("rule","target") else float(v) if v else None
                 for k,v in r.items()} for r in csv.DictReader(src) if float(r.get("level",1))==1.]


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC",
                          "Source Han Sans SC","Songti SC","SimHei") if s in fonts),None)
    if not cn:
        raise RuntimeError("A Simplified Chinese font is required")
    plt.rcParams.update({"font.family":["DejaVu Sans",cn],"font.size":10.3,"text.color":INK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.labelcolor":GRAY,"axes.titlecolor":INK})
    fig,(a,b,c) = plt.subplots(1,3,figsize=(15.2,6.1),gridspec_kw={"width_ratios":[1.2,1,1.05]})
    fig.subplots_adjust(left=.053,right=.97,bottom=.245,top=.722,wspace=.32)
    fig.text(.038,.902,"同一对更新，走到不同位置，旧损失的排序会改变",fontsize=18.7,weight="bold")
    fig.text(.04,.84,"Split CIFAR-100    /    五个新种子    /    45 个共同起点    /    交叉熵与准确率均在独立核验集上测量",fontsize=11.3,color=GRAY)
    for ax in (a,b,c):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE7ED",lw=.75)
    a.set_title("A   新 CE 降 1 nat 时的旧 CE 排序  (%)",loc="left",pad=14,size=11.9,weight="bold")
    b.set_title("B   校正带来的旧 CE 差  (×1,000)",loc="left",pad=14,size=11.9,weight="bold")
    c.set_title("C   事后比较，排序反转的比例  (%)",loc="left",pad=14,size=11.9,weight="bold")
    order = [r for r in rows("ordering") if not r["without_g"]]
    a.axhline(50,color=GRAY,ls="--",lw=1)
    for i,(k,color) in enumerate(zip(("ce_train_full","ce_train_length","ce_small","ce_large","ce_at_oracle"),
                                     (GRAY,GRAY,ORANGE,BLUE,TEAL))):
        vals = [100*mean(r[k] for r in order if r["seed"]==s) for s in SEEDS]
        m = mean(vals)
        a.bar(i,m,.64,color=color,alpha=.87)
        a.scatter([i+j*.08 for j in range(-2,3)],vals,s=22,color=color,edgecolor="white",lw=.85,zorder=4)
        a.text(i,max(vals)+3.1,f"{m:.1f}",color=color,weight="bold",size=9.6,ha="center")
    a.set(xticks=range(5),xticklabels=("Q","位移","125 张","全训练","核验*"),
          ylim=(0,104),yticks=range(0,101,25))
    pts = rows("pairs")
    b.axhline(0,color=GRAY,ls="--",lw=1)
    for s in SEEDS:
        values = [1000*mean(r[k+"_old_ce"] for r in pts if r["seed"]==s)
                  for k in ("matched","late","end")]
        b.plot(range(3),values,"o-",color="#9FB5C6",lw=1,markersize=4)
    avg = [1000*mean(r[k+"_old_ce"] for r in pts) for k in ("matched","late","end")]
    b.plot(range(3),avg,"o-",color=TEAL,lw=2.5,markersize=7)
    for i,v in enumerate(avg):
        b.text(i,v+2.1,f"{v:+.2f}",color=TEAL,size=10,ha="center",weight="bold",
               bbox=dict(facecolor="white",edgecolor="none",alpha=.95,pad=1.4))
    b.set(xticks=range(3),xticklabels=("1 nat","共同降幅","各自终点"),xlim=(-.25,2.25),
          ylim=(-25,15),yticks=(-20,-10,0,10))
    b.text(.02,.93,"C 减 F，负值有利",transform=b.transAxes,color=GRAY,size=9.6)
    changes = rows("shifts")
    for i,k in enumerate(("old_ce","old_kl","residual","q")):
        color = ORANGE if i==0 else BLUE
        values = [100*mean(r[k+"_reversed"] for r in changes if r["seed"]==s) for s in SEEDS]
        c.bar(i,mean(values),.62,color=color,alpha=.85)
        c.scatter([i+j*.075 for j in range(-2,3)],values,s=22,color=color,edgecolor="white",lw=.85,zorder=4)
        c.text(i,max(values)+3.3,f"{mean(values):.1f}",color=color,size=9.7,ha="center",weight="bold")
    c.set(xticks=range(4),xticklabels=("真实 CE","实测 KL","残差","Q"),
          ylim=(0,102),yticks=range(0,101,25))
    fig.text(.04,.126,"A   后三列为 Q 加标签梯度。* 核验梯度仅供事后诊断。小点为各个种子。    B   淡线为各个种子，深线为均值。共同降幅取两侧选轮终点降幅的较小值。",color=GRAY,size=10)
    fig.text(.04,.067,"C   五种非 C 分支中可同时比较的 446 对，从 1 nat 核验匹配点移至各自选轮终点。终点的新任务收益不同，反转比例只描述这两个位置。",color=GRAY,size=10)
    fig.savefig(D/"evidence.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
