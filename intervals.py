"""Plot the paired gain and three resampling intervals for each dataset."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root, path):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.left":False, "axes.spines.right":False,
                         "axes.edgecolor":"#8f9ba8", "text.color":"#193244"})
    fig, ax = plt.subplots(figsize=(3.34, 2.13))
    ax.axvline(0, color="#556577", linewidth=.9, linestyle="--")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4e7eb", linewidth=.5)
    for j, name in enumerate(["SciFact", "NFCorpus"]):
        base = root / name.lower()
        def read(k):
            return json.loads((base/(k+".json")).read_text())
        s = read("diagnostics")["paired"]["Fixed"]
        ci = [s["interval"], read("sensitivity")["cluster_interval"],
              read("robustness")["refit_percentiles"][::2]]
        y = 6.3 - j*4.6
        color = ["#155a86", "#a54c17"][j]
        ax.text(-11.8,y+1.04,name,weight="bold",color=color)
        for i,(lo,hi) in enumerate(ci):
            ax.hlines(y-i,lo*1000,hi*1000,color=color,lw=1.7)
            ax.plot(1000*s["mean"],y-i,"o",ms=4.6,color=color,markeredgecolor="white",mew=.65)
    ax.set(yticks=[6.3,5.3,4.3,1.7,.7,-.3],yticklabels=["Query","Cluster","Refit"]*2,
           ylim=(-1,8.4),xlim=(-12,19),xticks=[-10,-5,0,5,10,15],
           xlabel="Adaptive minus Fixed (nDCG@10 × 1,000)")
    ax.tick_params(axis="y",length=0)
    ax.tick_params(axis="x",length=2)
    fig.subplots_adjust(left=.175,bottom=.235,right=.992,top=.99)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--figure",type=Path,default=Path("paper/intervals.pdf"))
    args = p.parse_args()
    plot(args.output,args.figure)
