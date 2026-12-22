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
    fig,(a,b) = plt.subplots(1,2,figsize=(13.8,5.65),gridspec_kw={"width_ratios":[1,1.02]})
    fig.subplots_adjust(left=.142,right=.967,top=.705,bottom=.18,wspace=.32)
    fig.text(.028,.90,"定价比直接结转少走 10%，旧任务收益在种子间不一致",fontsize=17,weight="bold")
    fig.text(.028,.813,"十项 Permuted MNIST    /    三个种子    /    左图越低越好，右图只累计实际接受的校正长度",
             fontsize=11,color=GRAY)
    pairs = read("20","pairs")
    a.set_title("最终旧任务交叉熵的配对差",loc="left",pad=12)
    labels = ["定价 − 结转","定价 − 二维","等长二维 − 一维","等长四维 − 二维"]
    names = ["price4_minus_carry4","price4_minus_plane","trace2_minus_ray","trace4_minus_plane"]
    for i,name in enumerate(names):
        xs = [float(r["old_loss"])*1000 for r in pairs if r["contrast"]==name and r["seed"]!="mean"]
        val = mean(xs)
        col = GREEN if val<0 else RED
        a.plot([min(xs),max(xs)],[i,i],c="#b3bec9",lw=2)
        a.scatter(xs,[i]*3,s=40,c="white",edgecolors=col,zorder=3)
        a.scatter([val],[i],s=45,marker="D",c=col,zorder=4)
        a.text(val,i-.235,f"{val:+.3f}",va="center",ha="center",color=col)
    a.set(xticks=[-4,-2,0,2,4],xlim=(-4.4,4.4),ylim=(3.45,-.6),yticks=range(4),yticklabels=labels)
    a.set_xlabel("交叉熵差值 × 1,000    空心圆为种子，菱形为均值",color=GRAY,labelpad=10)
    a.axvline(0,color="#8194a3",lw=1,zorder=0)
    a.grid(axis="x",color="#e7edf0")
    b.set_title("每项任务实际使用的校正长度",loc="left",pad=12)
    rows = read("20","boundaries")
    ts = list(range(2,11))
    for name,label,col,style in (("trace2","等长二维",GRAY,"s--"),("trace4","等长四维",BLUE,"s-"),
                                 ("carry4","直接结转",RED,"o-"),("price4","在线定价",GREEN,"o-")):
        ys = [mean(float(r["path"]) for r in rows if r["arm"]==name and int(r["after"])==t) for t in ts]
        b.plot(ts,ys,style,lw=2,color=col,ms=5,label=label)
    b.set(xlim=(1.7,10.5),ylim=(.35,4.18),xticks=ts,yticks=[.5,1.,1.5,2.,2.7,3.5])
    b.legend(ncol=2,frameon=False,loc="upper left",fontsize=10.25,columnspacing=1.1)
    b.set_xlabel("任务编号    两个等长组使用外部参考长度",color=GRAY,labelpad=10)
    b.grid(axis="y",color="#e7edf0")
    for ax in a,b:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    fig.savefig(ROOT/"evidence.png",dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    main()
