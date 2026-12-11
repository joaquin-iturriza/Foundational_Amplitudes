# plot.py cannot: talk figures redrawn from points read off the paper's vector PDFs (data/zg_points.json, data/extract_zg.py);
# legend above the axes so both panels keep the same plot box (talk figure, Joaquin 2026-12-11)
import json, sys
sys.path.insert(0, "../..")
import plot_style as ps
d = json.load(open("data/zg_points.json"))
blue, green, purple, pink = "(0.122, 0.467, 0.706)", "(0.173, 0.627, 0.173)", "(0.58, 0.404, 0.741)", "(0.89, 0.467, 0.761)"
OUT = "/home/joaquin/work/FA/talks/students_dec2026/figs/"

def frame(ax):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-11, 5)
    ax.set_xlabel(r"$D_{\rm train}$"); ax.set_ylabel(r"$\langle(A_{\rm NN}-A_{\rm true})^2\rangle_{\rm test}$")
    ax._ps_fit_top = True  # legend sits above the axes, so make_room must not grow the range

def z4g(ax):
    x, y = zip(*d["zg"][pink][0]); ax.plot(x, y, "o-", color=ps.C.vermillion, label=r"$Zgggg$, MLP")
    x, y = zip(*d["lloca"][green][0]); ax.plot(x, y, "s--", color=ps.C.vermillion, label=r"$Zgggg$, LLoCa")

# left: Z+4g, MLP against LLoCa
fig, ax = ps.figure()
z4g(ax); frame(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False)
ps.save(fig, OUT + "zgggg_lloca_mlp")

# right: the same two curves with Z+1..3g (MLP) faded behind them
fig, ax = ps.figure()
for key, lab, col in [(blue, r"$Zg$", ps.C.blue), (green, r"$Zgg$", ps.C.green), (purple, r"$Zggg$", ps.C.purple)]:
    x, y = zip(*d["zg"][key][0]); ax.plot(x, y, "o-", color=col, alpha=0.3, label=lab + ", MLP")
z4g(ax); frame(ax)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False)
ps.save(fig, OUT + "zg_lloca_mlp")
