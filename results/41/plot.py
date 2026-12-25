"""Visual summary of independent tests and feasibility checks."""
from pathlib import Path
import csv
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager

D = Path(__file__).resolve().parent
INK,GRAY,TEAL,ORANGE,BLUE = "#182F41","#50677A","#007C75","#C05024","#325D9F"


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return list(csv.DictReader(src))


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next(f for f in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC",
                          "Source Han Sans SC","Songti SC","SimHei") if f in fonts)
    plt.rcParams.update({"font.family":["DejaVu Sans",cn],"font.size":10,"text.color":INK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.labelcolor":GRAY,"axes.titlecolor":INK})
    fig,(a,b,c) = plt.subplots(1,3,figsize=(14.2,5.7),gridspec_kw={"width_ratios":[1.14,1.06,1.05]})
    fig.subplots_adjust(left=.055,right=.965,bottom=.226,top=.712,wspace=.35)
    fig.text(.038,.903,"原双批校正保持领先，新增的终点选择降低了新任务准确率",fontsize=18,weight="bold")
    fig.text(.04,.828,"Split CIFAR-100   /   5 个配对种子   /   5 组独立训练   /   每组十项，已知任务编号，无旧样本回放",size=11.1,color=GRAY)
    for ax in (a,b,c):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE7ED",lw=.75)
    a.set_title("A   最终测试准确率  (%)",loc="left",pad=15,size=12,weight="bold")
    b.set_title("B   每个种子的准确率差  (pp)",loc="left",pad=15,size=12,weight="bold")
    c.set_title("C   新选择能否通过独立核验？",loc="left",pad=15,size=12,weight="bold")
    metrics = load("summary")
    indexed = {(int(float(r["seed"])),r["arm"]):float(r["final_pct"]) for r in metrics}
    for j,(k,color) in enumerate(zip("CPWSG",(TEAL,ORANGE,BLUE,GRAY,GRAY))):
        points = [indexed[i,k] for i in range(38,43)]
        a.plot([j-.27,j+.27],[mean(points)]*2,color=color,lw=2.4)
        a.scatter([j+x*.081 for x in range(-2,3)],points,color=color,edgecolors="white",lw=.7,s=28,zorder=4)
        a.text(j,max(points)+.27,f"{mean(points):.2f}",ha="center",size=10,color=color,weight="bold")
    a.set(xticks=range(5),xticklabels=("C","P","W","SGP","GPM"),yticks=range(71,78),ylim=(70.95,77))
    b.axhline(0,lw=.9,color=GRAY)
    for shift,l,r,color in ((-.18,"C","S",TEAL),(.18,"P","C",ORANGE)):
        bars = [indexed[i,l]-indexed[i,r] for i in range(38,43)]
        b.bar([j+shift for j in range(5)],bars,width=.34,color=color,label="C − SGP" if l=="C" else "P − C")
    b.set(xticks=range(5),xticklabels=range(38,43),yticks=(-.5,0,.5,1,1.5,2),ylim=(-.84,2.05))
    b.legend(loc="upper left",frameon=False,fontsize=10)
    changed = [r for r in load("points") if r["arm"]=="P" and not int(float(r["unchanged"]))]
    vals = [len(changed),sum(float(x["change_check_ce"])<=1e-10 for x in changed),
            sum(float(x["change_check_pct"])>=0 for x in changed),sum(int(float(x["q_holds"])) for x in changed)]
    for j,n in enumerate(vals):
        color = ORANGE if j==3 else BLUE
        c.bar(j,n,color=color,width=.65)
        c.text(j,n+.65,str(n),ha="center",weight="bold",size=11,color=color)
    c.set(xticks=range(4),xticklabels=("改动","损失达标","精度达标","同时达标"),yticks=(0,5,10,15,20),ylim=(0,25))
    fig.text(.04,.118,"C 为原双批校正，P 和 W 分别按历史代价和位移选择主干。左图的点表示各个种子，横线是均值。中图正值代表前者更高。",size=10,color=GRAY)
    fig.text(.04,.059,"右图只统计 P 实际改变终点的 22 次。独立核验以相同起点的未修改终点为参照。损失达标和精度达标两组可重叠。",size=10,color=GRAY)
    fig.savefig(D/"evidence.png",dpi=134)
    plt.close(fig)


if __name__=="__main__":
    main()
