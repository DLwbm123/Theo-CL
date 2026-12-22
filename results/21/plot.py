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
    fig,(a,b) = plt.subplots(1,2,figsize=(13.8,5.6),gridspec_kw={"width_ratios":[1,1.14]})
    fig.subplots_adjust(left=.124,right=.965,top=.69,bottom=.19,wspace=.36)
    fig.text(.03,.891,"四维双约束降低了扰动能量，真实旧任务损失没有稳定改善",fontsize=17,weight="bold")
    fig.text(.03,.802,"十项 Permuted MNIST    /    左图比较两条独立轨迹，右图固定同一个校正起点",fontsize=11,color=GRAY)
    pairs = [r for r in read("21","pairs") if r["contrast"]=="metric4_minus_plane" and r["seed"]!="mean"]
    a.set_title("四维双约束减原二维组",loc="left",pad=12)
    for i,key in enumerate(("acquired_loss","mean_damage","old_loss")):
        xs = [float(r[key])*1000 for r in pairs]
        val = mean(xs)
        col = GREEN if val<0 else RED
        a.plot([min(xs),max(xs)],[i,i],c="#b3bec9",lw=2)
        a.scatter(xs,[i-.10,i+.10,i],s=43,c="white",edgecolors=col,zorder=3)
        a.scatter([val],[i],s=45,marker="D",c=col,zorder=4)
        a.text(val,i-.27,f"{val:+.3f}",va="center",ha="center",color=col)
    a.set(xticks=[-6,-4,-2,0,2,4,6],xlim=(-6.5,7.3),ylim=(2.45,-.57),yticks=range(3),
          yticklabels=["学后旧损失","随后增量","最终旧损失"])
    a.set_xlabel("交叉熵差值 × 1,000    空心圆为种子，菱形为均值",color=GRAY,labelpad=11)
    a.axvline(0,color="#8194a3",lw=1,zorder=0)
    a.grid(axis="x",color="#e7edf0")
    rows = read("21","branches")
    def by_rule(rule):
        return {(r["seed"],r["task"],r["block"]):r for r in rows if r["arm"]==rule}
    left,right = by_rule("metric4"),by_rule("match4")
    assert left.keys()==right.keys()
    def diff(k,field):
        return 1e6*(float(left[k][field])-float(right[k][field]))
    pts = [(-diff(k,"written_energy"),diff(k,"old_change")) for k in left]
    b.set_title("四维双约束减同起点等长组",loc="left",pad=12)
    for x,y in pts:
        col = GREEN if y < -1e-6 else RED if y > 1e-6 else GRAY
        b.scatter(x,y,c=col,s=22,alpha=.68,linewidths=0)
    b.set(xlim=(-.024,.54),ylim=(-30,36),xticks=[0,.1,.2,.3,.4,.5],yticks=[-20,-10,0,10,20,30])
    b.text(.011,26,"旧损失较高  72 次",color=RED)
    b.text(.011,-24,"旧损失较低  60 次",color=GREEN)
    b.set_xlabel("节省的写回能量 × 1,000,000    另有 3 次持平",color=GRAY,labelpad=11)
    b.set_ylabel("旧交叉熵变化差 × 1,000,000",color=GRAY,labelpad=8)
    b.axhline(0,color="#8194a3",lw=1,zorder=0)
    b.grid(axis="y",color="#e7edf0")
    for ax in a,b:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    fig.savefig(ROOT/"evidence.png",dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    main()
