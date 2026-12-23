"""Static report figure from the paired and local checks."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent

def read(name):
    with (D/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":next(f for f in
        ("Hiragino Sans GB","Noto Sans CJK SC","Microsoft YaHei","PingFang SC","Songti SC","Arial Unicode MS")
        if f in fonts),"font.size":11,"axes.unicode_minus":False,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
        "axes.titleweight":"bold","axes.titlepad":16})
    rows = [r for r in read("pairs") if r["left"]=="turn" and r["right"]=="joint2"]
    loc = next(r for r in read("local") if r["section"]==r["subset"]=="all" and r["arm"]=="turn")
    fig, (a,b) = plt.subplots(1,2,figsize=(11.6,4.1))
    fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.8,wspace=.44)
    blue, green, red, ink = "#335e91","#00736c","#ad4330","#1b364a"
    y = np.arange(len(rows))
    a.axvline(0,color=ink,linewidth=1)
    for k,move,color,label in (("acquired_pct",-.13,red,"学后准确率"),("final_pct",.13,blue,"最终准确率")):
        values = np.array([float(r[k]) for r in rows])
        a.hlines(y+move,0,values,color=color,lw=2)
        a.scatter(values,y+move,color=color,s=35,label=label)
    a.set_yticks(y,["种子 "+r["seed"] for r in rows])
    a.set_xlim(-.162,.077)
    a.set_xticks([-.15,-.1,-.05,0,.05])
    a.invert_yaxis()
    a.set_title("终点转向减去原双批方案（百分点）",loc="left",color=ink)
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    b.set_title("225 个共同起点的单步变化",loc="left",color=ink)
    ys = np.arange(4)
    lo = np.array([225]+[int(loc[k+"_lower"]) for k in ("old","kl","current")])
    b.barh(ys,lo,height=.56,color=green,label="降低")
    b.barh(ys,225-lo,left=lo,height=.56,color=red,label="升高")
    for i,x in enumerate(lo):
        b.text(x/2,i,str(x),ha="center",va="center",color="white",weight="bold")
        if x<225:
            b.text((225+x)/2,i,str(225-x),ha="center",va="center",color="white",weight="bold")
    b.set_xlim(0,225)
    b.set_xticks([0,75,150,225])
    b.set_yticks(ys,["历史代理","旧项交叉熵","旧项 KL","当前交叉熵"])
    b.invert_yaxis()
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    for ax in (a,b):
        ax.tick_params(length=0,pad=8,labelcolor=ink)
    fig.savefig(D/"evidence.png",dpi=175,bbox_inches="tight",pad_inches=.22)


if __name__ == "__main__":
    main()
