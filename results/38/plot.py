"""Optional evidence figure from the public tables, using matplotlib and a CJK font."""
from pathlib import Path
import runpy
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parent
R = runpy.run_path(str(D/"review.py"))
LEVELS,SEEDS = R["LEVELS"],R["SEEDS"]
INK,GRAY,TEAL,ORANGE,BLUE,PURPLE = "#162D40","#526575","#007C75","#CB5125","#295FA6","#97478A"
COLORS = {"GPM":ORANGE,"SGP":PURPLE,"OWM":TEAL,"SC-GPM":BLUE,"full":INK}


def panel(stem):
    return [r for r in R["read"](stem) if r["origin"]=="recent" and r.get("task",3)>2]


def equal(rows,key):
    vals = [[r[key] for r in rows if r["seed"]==s] for s in SEEDS]
    assert min(map(len,vals))>0
    return mean(mean(v) for v in vals)


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((s for s in ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC",
                          "Source Han Sans SC","Songti SC","SimHei") if s in fonts),None)
    if not cn:
        raise RuntimeError("A Simplified Chinese font is required")
    plt.rcParams.update({"font.family":["DejaVu Sans",cn],"font.size":10.3,"text.color":INK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.labelcolor":GRAY,"axes.titlecolor":INK})
    fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(13.5,9.1))
    fig.subplots_adjust(left=.081,right=.97,bottom=.135,top=.826,wspace=.26,hspace=.65)
    fig.text(.047,.935,"学到相同程度，哪些更新对旧任务的损害更小？",fontsize=19,weight="bold")
    fig.text(.048,.889,"置换手写数字  /  共享线性读出  /  12 个种子，各含 8 个共同起点  /  近期加权起点，旧损失按任务等权",fontsize=11.5,color=GRAY)
    actions,fronts,summary = map(panel,("actions","fronts","summary"))
    for ax in (a,b,c,d):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE7ED",lw=.8)
    labels = ("A   投影方向的旧损失变化  (×1,000)",
              "B   理论最低代价与实际更新的区别",
              "C   预测两个方向相对好坏的正确率",
              "D   学习收益相同，准确率变化仍然不同")
    for ax,label in zip((a,b,c,d),labels):
        ax.set_title(label,loc="left",pad=14,size=12.5,weight="bold")
    a.axhline(0,color=GRAY,lw=.9)
    for m in R["RULES"][:-1]:
        rows = [r for r in actions if r["rule"]==m and r["level"]<.16]
        assert len(rows)==7*96 and all(r["train_hit"] and r["eval_hit"] for r in rows)
        for code in ("matched_old","pred_old"):
            y = [1000*equal([r for r in rows if r["level"]==v],code) for v in LEVELS[:-1]]
            pred = code=="pred_old"
            a.plot(LEVELS[:-1],y,lw=1.3 if pred else 2.,color=COLORS[m],
                   ls="--" if pred else "-",marker=None if pred else "o",ms=4,label=None if pred else m)
    a.set(xlim=(-.002,.083),ylim=(-.46,.83),xticks=[0,.02,.04,.06,.08],xlabel="新任务平方损失下降量")
    a.legend(frameon=False,ncol=2,loc="upper left",columnspacing=1.2,handlelength=1.5)
    a.text(.025,.625,"虚线为训练预测，实线为留出实测",transform=a.transAxes,color=GRAY,fontsize=9.3)
    for field,style,color,name in (("train_minimum","--",TEAL,"训练最低值"),
                                   ("eval_minimum","-",BLUE,"留出最低值")):
        y = [equal([r for r in fronts if r["level"]==v],field) for v in LEVELS]
        b.plot(LEVELS,y,ls=style,lw=2,color=color,label=name)
    trial = [r for r in actions if r["rule"]=="full" and r["train_hit"] and r["eval_hit"]]
    y = [equal([r for r in trial if r["level"]==v],"matched_old") for v in LEVELS]
    b.plot(LEVELS,y,color=INK,marker="o",ms=4,lw=2,label="沿完整解方向首达")
    b.set(ylim=(-.092,.006),xlim=(-.004,.165),xticks=[0,.04,.08,.12,.16],xlabel="新任务平方损失下降门槛")
    b.legend(frameon=False,loc="upper right",handlelength=1.7,fontsize=9.4)
    b.text(.022,.225,"两条最低值曲线允许超额学习",transform=b.transAxes,fontsize=9.1,color=GRAY,
           bbox=dict(boxstyle="round,pad=.25",edgecolor="none",facecolor="white",alpha=.91))
    for key,color,name in (("pred_old",TEAL,"完整二次模型"),("no_slope",BLUE,"仅曲率"),("distance2",ORANGE,"位移平方")):
        y = [100*row[key+"_order"] for row in summary]
        c.plot(range(8),y,lw=2.1,marker="o",ms=4,color=color,label=name)
        px,dy = {"pred_old":(3.45,5.),"no_slope":(3.38,3.),"distance2":(4.08,-6.)}[key]
        c.text(px,y[4]+dy,f"{y[4]:.1f}%",color=color,size=9.5,weight="bold",
               bbox=dict(boxstyle="round,pad=.08",edgecolor="none",facecolor="white"))
    c.axvline(4,ls=":",lw=1.,color=GRAY)
    c.set(xticks=range(8),xticklabels=[str(x).lstrip("0") for x in LEVELS],ylim=(19,103),
          yticks=[30,50,70,90],yticklabels=["30%","50%","70%","90%"],xlabel="新任务平方损失下降量，虚线为主门槛")
    c.legend(loc="lower left",frameon=False,fontsize=9,ncol=3,columnspacing=1.,handlelength=1.4)
    matched = [r for r in actions if r["level"]==.02 and r["eval_hit"]]
    keys = {(r["seed"],r["task"]) for r in matched if r["rule"]=="full"}
    names = ["GPM","SGP","OWM","SC-GPM","full"]
    for i,m in enumerate(names):
        subset = [r for r in matched if r["rule"]==m and (r["seed"],r["task"]) in keys]
        assert len(subset)==len(keys)
        for offset,k,color in ((-.17,"new",TEAL),(.17,"old",BLUE)):
            diff = equal(subset,"same_"+k+"_pct")-equal(subset,"start_"+k+"_pct")
            d.bar(i+offset,diff,width=.31,color=color)
            label = f"{diff:+.3f}" if abs(diff)<.01 else f"{diff:+.2f}"
            d.text(i+offset,diff+(.045 if diff>0 else -.06),label,size=8.5,color=color,ha="center",va="bottom" if diff>0 else "top")
    d.set(xticks=range(5),xticklabels=names[:-1]+["完整解方向"],ylim=(-.24,2.32),yticks=[0,.5,1,1.5,2],
          xlabel=f"收益 0.02，共同可达 {len(keys)}/96 处，单位为百分点")
    d.axhline(0,color=GRAY,lw=.85)
    d.legend([Line2D([0],[0],color=c,lw=6) for c in (TEAL,BLUE)],["新任务","旧任务"],frameon=False,loc="upper left",handlelength=1.2)
    fig.text(.049,.055,"A 只画四种投影均全部达标的七个门槛。B 的首达点每档有 85–96 处，按各档可达位置统计。负的旧损失变化表示旧任务改善。",color=GRAY,size=9.7)
    fig.text(.049,.026,"C 比较四种投影及原梯度，不含理论解。所有比较均先在种子内平均。投影为共同起点的方向诊断，不能据此推断完整训练的准确率排名。",color=GRAY,size=9.7)
    fig.savefig(D/"evidence.png",dpi=165)
    plt.close(fig)



def capacity_plot():
    rows = list(R["read"]("reach"))
    target = [r["eval_space"]/r["train_all"] for r in rows]
    rank = [r["free"]/100 for r in rows]
    geom = [r["train_space"]/r["train_all"] for r in rows]
    fig,(a,b) = plt.subplots(1,2,figsize=(12.35,5.55))
    fig.subplots_adjust(top=.74,left=.075,right=.97,wspace=.22,bottom=.195)
    fig.text(.05,.904,"保护空间剩下多少维，能否决定新任务学得动？",weight="bold",size=17)
    fig.text(.05,.82,"新置换序列  /  12 个种子 × 38 个共同起点  /  目标为全空间训练最大收益的 50%  /  橙点为判错的位置",color=GRAY)
    for i,(ax,x) in enumerate(((a,rank),(b,geom))):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(color="#DFE7ED",lw=.7)
        ax.axhline(.5,color=INK,ls="--",lw=.8)
        ax.axvline(.5,color=INK,ls="--",lw=.8)
        ax.set(xlim=(0,1.03),ylim=(0,1.05),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
        ax.plot([0,1],[0,1],c="#95A3AD",lw=1.1,zorder=1)
        correct = [(u>=.5)==(v>=.5) for u,v in zip(x,target)]
        for yes in (True,False):
            points = [(u,v) for u,v,c in zip(x,target,correct) if c==yes]
            ax.scatter(*zip(*points),s=17 if yes else 23,alpha=.49 if yes else .95,
                       color=TEAL if yes else ORANGE,edgecolors="none",zorder=3)
        ax.set_title(("A   只按维数估计" if not i else "B   加入学习方向和曲率")+f"     {sum(correct)}/{len(rows)} 判对",
                     loc="left",pad=12,weight="bold",size=12.5)
        ax.set_xlabel(["剩余维数占比","训练预测的剩余空间可达比例"][i],labelpad=7)
    a.set_ylabel("留出实测的剩余空间可达比例",labelpad=7)
    fig.text(.05,.045,"分母均为同一起点全空间训练最大收益。两条虚线分别代表预测与实测门槛。44 个真正可行的位置中，几何公式识别出 41 个，维数规则识别出 0 个。",size=9.2,color=GRAY)
    fig.savefig(D/"capacity.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
    capacity_plot()
