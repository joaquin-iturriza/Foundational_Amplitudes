# plot.py cannot: talk figures redrawn from points read off the paper's vector PDFs (data/zg_points.json, data/extract_zg.py);
# legend above the axes, which ps.save refuses: Joaquin asked for it on this talk figure (2026-12-11), so both
# panels are laid out by hand on one canvas size with the same axes box and saved directly
import json, sys
sys.path.insert(0, "../..")
import plot_style as ps
import matplotlib.pyplot as plt

def panel():
    fig = plt.figure(figsize=(4.0, 4.2))
    return fig, fig.add_axes([0.22, 0.13, 0.74, 0.62])

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT + name + "." + ext, dpi=200)
d = json.load(open("data/zg_points.json"))
blue, green, purple, pink = "(0.122, 0.467, 0.706)", "(0.173, 0.627, 0.173)", "(0.58, 0.404, 0.741)", "(0.89, 0.467, 0.761)"
OUT = "/home/joaquin/work/FA/talks/students_dec2026/figs/"

def frame(ax, ylo):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(ylo, 5)
    ax.set_xlabel(r"$D_{\rm train}$"); ax.set_ylabel(r"$\langle(A_{\rm NN}-A_{\rm true})^2\rangle_{\rm test}$")

def z4g(ax):
    x, y = zip(*d["zg"][pink][0]); ax.plot(x, y, "o-", color=ps.C.vermillion, label=r"$Zgggg$, MLP")
    x, y = zip(*d["lloca"][green][0]); ax.plot(x, y, "s--", color=ps.C.vermillion, label=r"$Zgggg$, LLoCa")

# left: Z+4g, MLP against LLoCa
fig, ax = panel()
z4g(ax); frame(ax, 3e-6)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, frameon=False, fontsize=10)
save(fig, "zgggg_lloca_mlp")

# right: the same two curves with Z+1..3g (MLP) faded behind them
fig, ax = panel()
for key, lab, col in [(blue, r"$Zg$", ps.C.blue), (green, r"$Zgg$", ps.C.green), (purple, r"$Zggg$", ps.C.purple)]:
    x, y = zip(*d["zg"][key][0]); ax.plot(x, y, "o-", color=col, alpha=0.3, label=lab + ", MLP")
z4g(ax); frame(ax, 1e-11)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, fontsize=10)
save(fig, "zg_lloca_mlp")
