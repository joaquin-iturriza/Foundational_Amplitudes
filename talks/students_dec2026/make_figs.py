# plot.py cannot: explanatory schematics for a talk (diagrams, boxes and arrows), not data figures
"""Schematic figures of the students' talk (talks/students_dec2026), drawn from formulas only, no run data.

    .venv-cpu/bin/python talks/students_dec2026/make_figs.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import plot_style as ps  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
C = ps.CYCLE
FS = 15


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", name)


def canvas(w=7.0, h=3.6):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color, fs=FS, alpha=0.18):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=matplotlib.colors.to_rgba(color, alpha), ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, color="k", text=None, fs=FS, off=(0, 0.15), lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=14, color=color, lw=lw,
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", va="bottom",
                fontsize=fs, color=color)


# ------------------------------------------------------------------ neural network
def network():
    fig, ax = canvas(7.6, 3.6)
    layers = [3, 5, 5, 1]
    xs = [0.6, 2.0, 3.4, 4.8]
    pos = []
    for x, n in zip(xs, layers):
        ys = np.linspace(0.5, 3.1, n) if n > 1 else [1.8]
        pos.append([(x, y) for y in ys])
    for l in range(len(pos) - 1):
        for a in pos[l]:
            for b in pos[l + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color="0.6", lw=0.6, zorder=1)
    cols = [C[0], C[2], C[2], C[1]]
    for l, P in enumerate(pos):
        for (x, y) in P:
            ax.add_patch(Circle((x, y), 0.17, fc="white", ec=cols[l], lw=1.6, zorder=2))
    for i, (x, y) in enumerate(pos[0]):
        ax.text(x - 0.3, y, f"$x_{i + 1}$", ha="right", va="center", fontsize=FS)
    ax.text(xs[-1] + 0.3, 1.8, r"$f_\theta(x)$", ha="left", va="center", fontsize=FS)
    # one neuron, zoomed
    hx, hy = pos[1][2]
    ax.add_patch(Circle((hx, hy), 0.17, fc=matplotlib.colors.to_rgba(C[2], 0.35), ec=C[2], lw=1.6, zorder=3))
    ax.annotate("", xy=(5.75, 2.9), xytext=(hx + 0.15, hy + 0.1),
                arrowprops=dict(arrowstyle="-", color=C[2], lw=1.0, ls="--"))
    box(ax, 5.75, 2.35, 1.8, 1.0, r"$h=\phi\left(\sum_j w_j x_j + b\right)$", C[2], fs=12)
    ax.text(6.65, 1.9, r"weights $w$, bias $b$" + "\n" + r"$\theta=\{w,b\}$", ha="center", va="top", fontsize=12)
    save(fig, "nn_schematic")


def activations():
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    x = np.linspace(-4, 4, 400)
    from math import erf
    gelu = 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    ax.plot(x, np.maximum(x, 0), color=C[0], label=r"ReLU, $\max(0,x)$")
    ax.plot(x, gelu, color=C[1], ls="--", label=r"GELU, $x\,\Phi(x)$")
    ax.plot(x, np.tanh(x), color=C[2], label=r"$\tanh x$")
    ax.plot(x, 1 / (1 + np.exp(-x)), color=C[3], label=r"sigmoid, $1/(1+e^{-x})$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\phi(x)$")
    ax.set_ylim(-1.3, 4.2)
    ax.legend(loc="upper left", fontsize=11)
    save(fig, "activations")


def loss2d(t1, t2):
    return 0.5 * (t1 ** 2 + 6 * t2 ** 2) + 0.3 * np.sin(2 * t1) * np.cos(2 * t2)


def grad2d(t1, t2, e=1e-5):
    return np.array([(loss2d(t1 + e, t2) - loss2d(t1 - e, t2)) / (2 * e),
                     (loss2d(t1, t2 + e) - loss2d(t1, t2 - e)) / (2 * e)])


def training():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    g1, g2 = np.meshgrid(np.linspace(-3.2, 3.2, 200), np.linspace(-1.6, 1.6, 200))
    a1.contourf(g1, g2, loss2d(g1, g2), levels=20, cmap="Blues_r", alpha=0.8)
    th = np.array([-2.9, 1.3])
    path, Ls = [th.copy()], [loss2d(*th)]
    for _ in range(40):
        th = th - 0.12 * grad2d(*th)
        path.append(th.copy())
        Ls.append(loss2d(*th))
    path = np.array(path)
    a1.plot(path[:, 0], path[:, 1], "o-", color=C[1], ms=3, lw=1.2)
    a1.set_xlabel(r"$\theta_1$")
    a1.set_ylabel(r"$\theta_2$")
    a1.text(0.03, 0.04, r"$\theta \to \theta - \eta\,\nabla_\theta L$", transform=a1.transAxes, fontsize=FS,
            bbox=dict(fc="white", ec="none", alpha=0.85))
    a1.grid(False)
    a2.plot(np.arange(len(Ls)), Ls, color=C[1])
    a2.set_xlabel(r"training step $t$")
    a2.set_ylabel(r"$L(\theta_t)=\langle (f_{\theta_t}(x)-y)^2\rangle$")
    fig.tight_layout()
    save(fig, "training")


def learning_rate():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    t = np.linspace(-3.0, 3.0, 200)
    a1.plot(t, t ** 2, color="0.5", lw=1.0)
    runs = [(0.03, r"$\eta$ too small", C[0]), (0.3, r"$\eta$ about right", C[2]), (1.05, r"$\eta$ too large", C[1])]
    for eta, lab, col in runs:
        th, P = -1.8, []
        for _ in range(6):
            P.append(th)
            th = th - eta * 2 * th
        P = np.array(P)
        a1.plot(P, P ** 2, "o-", color=col, ms=3.5, lw=1.0, label=lab)
        steps = []
        th = -1.8
        for _ in range(15):
            steps.append(th ** 2)
            th = th - eta * 2 * th
        a2.plot(np.arange(15), steps, color=col, label=lab)
    a1.set_xlabel(r"$\theta$")
    a1.set_ylabel(r"$L(\theta)$")
    a1.set_ylim(-0.2, 9.5)
    a2.set_yscale("log")
    a2.set_xlabel(r"training step $t$")
    a2.set_ylabel(r"$L(\theta_t)$")
    a2.legend(loc="lower left", fontsize=11)
    fig.tight_layout()
    save(fig, "learning_rate")


# ------------------------------------------------------------------ amplitudes
def amplitude():
    fig, ax = canvas(8.0, 3.4)
    # q qbar -> g* -> t tbar, H off the top line
    q1, q2, v1, v2 = (0.3, 3.0), (0.3, 0.6), (1.3, 1.8), (2.5, 1.8)
    ax.plot(*zip(q1, v1), color="k", lw=1.5)
    ax.plot(*zip(q2, v1), color="k", lw=1.5)
    xs = np.linspace(v1[0], v2[0], 200)
    ax.plot(xs, v1[1] + 0.07 * np.sin((xs - v1[0]) * 2 * np.pi / 0.2), color=C[2], lw=1.4)
    tH = (3.0, 2.4)
    ax.plot(*zip(v2, tH), color=C[1], lw=1.8)
    ax.plot(*zip(tH, (3.6, 3.0)), color=C[1], lw=1.8)
    ax.plot(*zip(v2, (3.6, 0.6)), color=C[1], lw=1.8)
    ax.plot(*zip(tH, (3.75, 2.15)), color=C[4], lw=1.5, ls="--")
    for p, s, al in [((0.15, 3.1), r"$q(p_1)$", "right"), ((0.15, 0.5), r"$\bar q(p_2)$", "right"),
                     ((3.7, 3.05), r"$t(p_3)$", "left"), ((3.7, 0.55), r"$\bar t(p_4)$", "left"),
                     ((3.85, 2.1), r"$H(p_5)$", "left")]:
        ax.text(*p, s, ha=al, va="center", fontsize=FS)
    ax.text(1.9, 2.05, r"$g$", ha="center", fontsize=FS, color=C[2])
    arrow(ax, (4.7, 1.8), (5.5, 1.8))
    ax.text(6.7, 1.8, r"$|\mathcal{M}|^2(p_1,\dots,p_5)$" + "\n" + r"$\propto$ probability of the collision",
            ha="center", va="center", fontsize=FS)
    save(fig, "amplitude")


def diagram_count():
    # tree-level Feynman diagrams for gg -> n gluons (Mangano and Parke, Phys. Rept. 200 (1991) 301)
    n = np.array([2, 3, 4, 5, 6, 7, 8])
    d = np.array([4, 25, 220, 2485, 34300, 559405, 10525900])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.semilogy(n, d, "o-", color=C[0], label=r"$gg\to n\,g$, tree level")
    ax.set_xlabel(r"final-state gluons $n$")
    ax.set_ylabel(r"Feynman diagrams")
    ax.legend(loc="upper left", fontsize=11)
    save(fig, "diagram_count")


# ------------------------------------------------------------------ uncertainties
def het_loss():
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    A = np.linspace(-6.5, 4.5, 400)
    mu, sig, At = 0.3, 1.0, 1.4
    ax.plot(A, np.exp(-(A - mu) ** 2 / (2 * sig ** 2)) / (np.sqrt(2 * np.pi) * sig), color=C[0],
            label=r"$p(A|x)=\mathcal{N}(A\,|\,\bar A(x),\sigma(x)^2)$")
    ax.axvline(mu, color=C[0], ls=":", lw=1.2)
    ax.axvline(At, color=C[1], lw=1.4, label=r"true $A_{\rm true}(x)$")
    ax.annotate("", xy=(mu + sig, 0.242), xytext=(mu, 0.242), arrowprops=dict(arrowstyle="<->", color=C[0]))
    ax.text(mu + sig / 2, 0.255, r"$\sigma(x)$", ha="center", fontsize=FS, color=C[0])
    ax.text(mu - 0.1, 0.02, r"$\bar A(x)$", ha="right", fontsize=FS, color=C[0])
    ax.set_xlabel(r"amplitude $A$")
    ax.set_ylabel(r"$p(A|x)$")
    ax.set_ylim(0, 0.62)
    ax.legend(loc="upper left", fontsize=11)
    save(fig, "het_gauss")


# ------------------------------------------------------------------ symmetries
def symmetry():
    fig, ax = canvas(8.6, 3.8)
    # commuting square on the left
    box(ax, 0.2, 2.6, 1.5, 0.8, r"$\{p_i\}$", C[0])
    box(ax, 2.9, 2.6, 1.5, 0.8, r"$\{\Lambda p_i\}$", C[0])
    box(ax, 1.55, 0.3, 1.5, 0.8, r"$|\mathcal{M}|^2$", C[1])
    arrow(ax, (1.75, 3.0), (2.85, 3.0), text=r"$\Lambda$")
    arrow(ax, (0.95, 2.55), (2.05, 1.15), text=r"$f$", off=(-0.35, -0.1))
    arrow(ax, (3.65, 2.55), (2.55, 1.15), text=r"$f$", off=(0.35, -0.1))
    # two routes on the right
    ax.text(4.95, 3.55, "use the invariants", fontsize=FS, va="center")
    box(ax, 4.95, 2.45, 1.15, 0.75, r"$p_i$", C[0], fs=12)
    box(ax, 6.35, 2.45, 1.15, 0.75, r"$p_i\cdot p_j$", C[2], fs=12)
    box(ax, 7.75, 2.45, 0.75, 0.75, "MLP", "0.5", fs=12)
    arrow(ax, (6.12, 2.82), (6.33, 2.82))
    arrow(ax, (7.52, 2.82), (7.73, 2.82))
    ax.text(4.95, 1.65, "or make every layer commute", fontsize=FS, va="center")
    box(ax, 4.95, 0.3, 1.0, 0.75, r"$p_i$", C[0], fs=12)
    box(ax, 6.2, 0.3, 1.0, 0.75, r"$\ell_1$", C[2], fs=12)
    box(ax, 7.45, 0.3, 1.0, 0.75, r"$\ell_2$", C[2], fs=12)
    arrow(ax, (5.97, 0.67), (6.18, 0.67))
    arrow(ax, (7.22, 0.67), (7.43, 0.67))
    ax.text(6.7, 1.15, r"$\ell(\Lambda x)=\Lambda\,\ell(x)$", ha="center", fontsize=12)
    save(fig, "symmetry")


def lgatr():
    fig, ax = canvas(5.4, 4.0)
    grades = [("scalar", "1", C[0]), ("vector", r"$\gamma^\mu$", C[1]), ("bivector", r"$\gamma^\mu\gamma^\nu$", C[2]),
              ("axial vector", r"$\gamma^\mu\gamma^5$", C[3]), ("pseudoscalar", r"$\gamma^5$", C[4])]
    hs = [0.3, 0.75, 1.0, 0.75, 0.3]
    y = 3.75
    for (name, sym, col), h in zip(grades, hs):
        y -= h + 0.08
        for x0 in (0.2, 2.75):
            ax.add_patch(FancyBboxPatch((x0, y), 1.0, h, boxstyle="round,pad=0.01,rounding_size=0.05",
                                        fc=matplotlib.colors.to_rgba(col, 0.25), ec=col, lw=1.2))
        ax.text(0.7, y + h / 2, sym, ha="center", va="center", fontsize=14)
        ax.text(3.25, y + h / 2, sym, ha="center", va="center", fontsize=14)
        ax.text(3.95, y + h / 2, name, ha="left", va="center", fontsize=14)
        arrow(ax, (1.25, y + h / 2), (2.7, y + h / 2), color=col, lw=1.1)
    ax.text(1.97, 3.85, "linear layer", ha="center", fontsize=15)
    ax.text(0.2, -0.05, r"attention $\propto \langle q,k\rangle = q^0k^0-\vec q\cdot\vec k$", ha="left",
            va="top", fontsize=15)
    ax.set_ylim(-0.5, 4.1)
    save(fig, "lgatr_schematic")


# ------------------------------------------------------------------ scaling-law setup
PROCS = [  # (family row, n_f, label)
    (4, 2, r"$Zg$"), (4, 3, r"$Zgg$"), (4, 4, r"$Zggg$"), (4, 5, r"$Zgggg$"),
    (3, 2, r"$WZ$"), (3, 3, r"$WZg$"), (3, 4, r"$WZgg$"),
    (2, 3, r"$WWZ$"),
    (1, 3, r"$\gamma\gamma g$"), (1, 4, r"$\gamma\gamma gg$"),
    (0, 3, r"$t\bar tH$"),
]
ROWS = [r"$q\bar q\to t\bar tH$", r"$gg\to\gamma\gamma+n\,g$", r"$q\bar q\to WWZ$", r"$q\bar q\to WZ+n\,g$",
        r"$q\bar q\to Z+n\,g$"]


def processes():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for r, nf, lab in PROCS:
        col = C[r]
        ax.plot(nf, r, "o", color=col, ms=9)
        ax.text(nf + 0.1, r, lab, ha="left", va="center", fontsize=13)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels(ROWS, fontsize=12)
    ax.set_xticks([2, 3, 4, 5])
    ax.set_xlim(1.6, 5.8)
    ax.set_ylim(-0.5, 4.5)
    ax.set_xlabel(r"final-state particles $n_f$")
    save(fig, "processes")


def dof():
    fig, ax = canvas(8.0, 3.4)
    c = (2.0, 1.7)
    arrow(ax, (0.2, 1.7), (1.75, 1.7), color=C[0], lw=2)
    arrow(ax, (3.8, 1.7), (2.25, 1.7), color=C[0], lw=2)
    ang = np.deg2rad([60, 105, 150, 215, 265, 320])
    for i, a in enumerate(ang):
        arrow(ax, (c[0] + 0.2 * np.cos(a), c[1] + 0.2 * np.sin(a)),
              (c[0] + 1.35 * np.cos(a), c[1] + 1.35 * np.sin(a)), color=C[1], lw=1.4)
    ax.text(c[0] + 1.5 * np.cos(ang[0]), c[1] + 1.5 * np.sin(ang[0]), r"$p_1$", fontsize=FS, ha="center")
    ax.text(c[0] + 1.55 * np.cos(ang[-1]), c[1] + 1.55 * np.sin(ang[-1]), r"$p_{n_f}$", fontsize=FS, ha="center")
    lines = [r"$n_f$ on-shell momenta:  $+3n_f$",
             r"energy and momentum conservation:  $-4$",
             r"$d = 3n_f - 4$",
             r"$L \propto D_{\rm train}^{-\alpha}$,  $\alpha \gtrsim 4/d$"]
    for i, s in enumerate(lines):
        ax.text(4.4, 2.8 - 0.65 * i, s, fontsize=FS + (1 if i >= 2 else 0), va="center")
    save(fig, "dof")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (network, activations, training, learning_rate, amplitude, diagram_count, het_loss, symmetry, lgatr,
              processes, dof):
        f()
