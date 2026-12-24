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
R = runpy.run_path(str(D/"bridge.py"))
SEEDS = R["SEEDS"]
INK,GRAY,TEAL,ORANGE,BLUE = "#182F41","#50677A","#007C75","#C05024","#325D9F"


def rows(name):
    with (D/(name+".csv")).open() as src:
        return [{k:v if k in ("rule","target") else float(v) if v else None
                 for k,v in r.items()} for r in csv.DictReader(src) if float(r["level"])==1.]


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC",
                          "Source Han Sans SC","Songti SC","SimHei") if s in fonts),None)
    if not cn:
        raise RuntimeError("A Simplified Chinese font is required")
    plt.rcParams.update({"font.family":["DejaVu Sans",cn],"font.size":10.3,"text.color":INK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.labelcolor":GRAY,"axes.titlecolor":INK})
    fig,(a,b) = plt.subplots(1,2,figsize=(13.4,5.95),gridspec_kw={"width_ratios":[.94,1.13]})
    fig.subplots_adjust(left=.065,right=.976,bottom=.233,top=.733,wspace=.21)
    fig.text(.043,.908,"预测分布漂移小，旧任务的分类损失就低吗？",fontsize=19,weight="bold")
    fig.text(.045,.846,"Split CIFAR-100   /   共享起点   /   当前交叉熵下降 1 nat   /   独立核验，每个种子等权",fontsize=11.6,color=GRAY)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#E2E9EF",lw=.8)
    a.set_title("A   候选规则两两排序的正确率  (%)",loc="left",pad=15,size=12.5,weight="bold")
    b.set_title("B   旧任务真实损失变化的分解  (×1,000 nat)",loc="left",pad=15,size=12.5,weight="bold")
    order = [r for r in rows("ordering") if r["valid"] and not r["without_g"]]
    a.axhline(50,color=GRAY,ls="--",lw=1.15)
    for i,k in enumerate(("full","zero","length")):
        for target,off,c in (("ce",-.18,ORANGE),("kl",.18,TEAL)):
            active = [r for r in order if r["target"]=="matched_old_"+target]
            samples = [100*mean(r["train_"+k] for r in active if r["seed"]==s) for s in SEEDS]
            m = mean(samples)
            a.bar(i+off,m,.325,color=c,alpha=.85)
            a.scatter([i+off+j*.041 for j in range(-2,3)],samples,s=21,color=c,edgecolor="white",lw=.8,zorder=4)
            a.text(i+off,max(samples)+3.5,f"{m:.2f}",color=c,size=10,ha="center",weight="bold")
    a.set(ylim=(0,103),yticks=(0,25,50,75,100),xticks=range(3),xticklabels=("历史模型 Q","去掉一次项","位移平方"))
    a.legend([Line2D([0],[0],color=c,lw=6) for c in (ORANGE,TEAL)],["真实 CE","教师 KL"],
             loc="upper right",ncol=2,frameon=False,handlelength=1.1,columnspacing=1.3,fontsize=9.4)
    data = rows("rules")
    b.axhline(0,color=GRAY,lw=.9)
    for i,k in enumerate("CFGSOK"):
        values = [r for r in data if r["rule"]==k]
        kl,rest,ce = [1000*mean(r[key] for r in values) for key in ("matched_old_kl","residual","matched_old_ce")]
        b.bar(i,kl,.54,color=TEAL)
        b.bar(i,rest,.54,color="#ADCAE7")
        b.scatter(i,ce,s=49,c=ORANGE,edgecolor="white",lw=.8,zorder=5)
        b.text(i,rest-1.1,f"{ce:.2f}",color=ORANGE,size=9.2,ha="center",va="top",weight="bold")
    b.set(xticks=range(6),xticklabels=("C","F","GPM","SGP","OWM","SC-GPM"),ylim=(-26.5,15.5),yticks=(-20,-10,0,10))
    b.legend([Line2D([0],[0],lw=6,color=TEAL),Line2D([0],[0],lw=6,color="#ADCAE7"),
              Line2D([0],[0],marker="o",ls="",color=ORANGE)],["KL 变化","标签残差","CE 变化"],
             frameon=False,loc="upper left",handlelength=1.15,ncol=3,columnspacing=1.1,fontsize=9.4)
    fig.text(.044,.104,"A   只排 F、G、S、O、K，44 个位置共 436 对。白边小点为种子均值，虚线为 50%。",color=GRAY,size=10.2)
    fig.text(.044,.051,"B   柱形为两个可相加的分量，橙点与橙字是它们的和。负值表示旧 CE 改善。各规则核验达标 43–45 处，分解为事后分析。",color=GRAY,size=10.2)
    fig.savefig(D/"evidence.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
