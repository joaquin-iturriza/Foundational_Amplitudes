# plot.py cannot: talk figure redrawn from points read off the paper's vector PDFs (data/zg_points.json, data/extract_zg.py)
import json, sys
sys.path.insert(0, "../..")
import plot_style as ps
d = json.load(open("data/zg_points.json"))
blue, green, purple, pink = "(0.122, 0.467, 0.706)", "(0.173, 0.627, 0.173)", "(0.58, 0.404, 0.741)", "(0.89, 0.467, 0.761)"
fig, ax = ps.figure()
for key, lab, col in [(blue, r"$q\bar q\to Zg$", ps.C.blue), (green, r"$q\bar q\to Zgg$", ps.C.green),
                      (purple, r"$q\bar q\to Zggg$", ps.C.purple), (pink, r"$q\bar q\to Zgggg$", ps.C.vermillion)]:
    x, y = zip(*d["zg"][key][0]); ax.plot(x, y, "o-", color=col, label=lab + " MLP")
x, y = zip(*d["lloca"][green][0]); ax.plot(x, y, "s--", color=ps.C.vermillion, label=r"$q\bar q\to Zgggg$ LLoCa")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$D_{\rm train}$"); ax.set_ylabel(r"$\langle(A_{\rm NN}-A_{\rm true})^2\rangle_{\rm test}$")
ps.legend(ax, "lower left")
ax.set_ylim(1e-15, 10); ax._ps_fit_top = True  # legend sits in the empty lower left, so make_room must not grow the range
ps.save(fig, "/home/joaquin/work/FA/talks/students_dec2026/figs/zg_lloca_mlp")
