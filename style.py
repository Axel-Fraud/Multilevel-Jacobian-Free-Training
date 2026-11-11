"""Consistent, report-ready figures. PNG + embedded-font PDF exports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ROOT
C={"Implicit":"#233B6E","Fine JFB":"#D55E00","Adaptive JFB":"#8E5EA2",
   "MLMC-JFB":"#009E73","Coarse JFB":"#CC79A7"}
BLUE="#0072B2";TEAL="#009E73";GOLD="#E69F00";INK="#202B40"

def setup():
    plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"stix",
      "font.size":12,"axes.titlesize":14,"axes.titleweight":"normal",
      "axes.titlepad":13,"axes.labelsize":14,"axes.labelpad":8,
      "xtick.labelsize":11,"ytick.labelsize":11,"legend.fontsize":10,
      "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#94A3B8",
      "text.color":INK,"axes.labelcolor":INK,"xtick.color":"#475569",
      "ytick.color":"#475569","grid.color":"#CBD5E1","grid.alpha":.45,
      "lines.linewidth":2.4,"lines.markersize":5,"pdf.fonttype":42,
      "savefig.facecolor":"white","figure.facecolor":"white"})

def title(fig,name,subtitle):
    fig.suptitle(name,fontsize=18,fontweight="normal",x=.5,ha="center")
    fig.supxlabel(subtitle,fontsize=10,color="#475569")

def save(fig,name):
    (ROOT/"Figures").mkdir(exist_ok=True)
    for suffix in ("png","pdf"):
        fig.savefig(ROOT/"Figures"/f"{name}.{suffix}",dpi=250,bbox_inches="tight",pad_inches=.18)
    if not name.startswith("P4"):
        fig.canvas.draw()
        folder=ROOT/"Figures"/"Panels";folder.mkdir(exist_ok=True)
        renderer=fig.canvas.get_renderer()
        for i,ax in enumerate(fig.axes):
            if ax.get_label()=="<colorbar>":continue
            bounds=ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).expanded(1.04,1.08)
            fig.savefig(folder/f"{name}_Panel_{i+1}.pdf",bbox_inches=bounds,pad_inches=.08)
    plt.close(fig)

def grid(ax):ax.grid(True,which="major",alpha=.45)
