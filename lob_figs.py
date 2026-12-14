"""Publication figures. Palette validated with the dataviz six-checks script."""

import numpy as np
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch

from lob_core import arctan_law_imbalance

BLUE, VERM, GREEN, PURP = "#0072B2", "#D55E00", "#009E73", "#7B3294"
INK, INK2, MUTED = "#1a1a1a", "#4a4a4a", "#8a8a8a"
GRID = "#e2e2e0"
CAT = [BLUE, VERM, GREEN, PURP]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "figure.dpi": 200, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

DIVERGING = LinearSegmentedColormap.from_list("bd", [BLUE, "#f2f2f0", VERM])


def grid(ax, axis="both"):
    ax.grid(True, which="major", axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ----------------------------------------------------------------- figure 1
def fig_mechanism():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                                   gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) the two queues and their three event streams
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 10); ax1.axis("off")
    # the two death arrows point outward, away from the mid, so neither label
    # lands in the gap between the queues
    for x0, n, col, name, sgn in ((1.1, 6, BLUE, "bid queue  $Q_b$", -1),
                                  (6.4, 4, VERM, "ask queue  $Q_a$", +1)):
        for i in range(n):
            ax1.add_patch(Rectangle((x0, 1.4 + i * 0.62), 2.5, 0.5,
                                    facecolor=col, alpha=0.30,
                                    edgecolor=col, lw=0.7))
        ax1.text(x0 + 1.25, 0.75, name, ha="center", color=INK, fontsize=8.5)
        ax1.text(x0 + 1.25, 1.4 + n * 0.62 + 0.78, r"$\lambda$",
                 ha="center", color=GREEN, fontsize=10)
        ax1.add_patch(FancyArrowPatch((x0 + 1.25, 1.4 + n * 0.62 + 0.62),
                                      (x0 + 1.25, 1.4 + n * 0.62 + 0.08),
                                      arrowstyle="-|>", mutation_scale=9,
                                      color=GREEN, lw=1.0))
        tail = x0 - 0.18 if sgn < 0 else x0 + 2.68
        head = tail + sgn * 0.78
        ax1.add_patch(FancyArrowPatch((tail, 1.55), (head, 1.55),
                                      arrowstyle="-|>", mutation_scale=9,
                                      color=INK2, lw=1.0))
        ax1.text(head + sgn * 0.12, 1.44, r"$\mu + \theta n$",
                 ha="right" if sgn < 0 else "left", color=INK2, fontsize=9)
    ax1.plot([5.15, 5.15], [1.0, 7.0], color=MUTED, lw=0.7, ls=(0, (3, 3)))
    ax1.text(5.15, 7.35, "mid price", ha="center", color=MUTED, fontsize=7.5)
    ax1.text(0.15, 9.35, "(a)  each side is a birth-death process",
             color=INK, fontsize=9)
    ax1.text(0.15, 8.6,
             "the price moves when either queue empties",
             color=INK2, fontsize=7.5)

    # (b) p_up is the polar angle of the point (Q_ask, Q_bid)
    n = 400
    x = np.linspace(0.001, 1, n); y = np.linspace(0.001, 1, n)
    X, Y = np.meshgrid(x, y)
    Z = (2 / np.pi) * np.arctan2(Y, X)
    im = ax2.pcolormesh(X, Y, Z, cmap=DIVERGING, vmin=0, vmax=1,
                        shading="auto", rasterized=True)
    for p in (0.2, 0.35, 0.5, 0.65, 0.8):
        phi = p * np.pi / 2
        ax2.plot([0, np.cos(phi)], [0, np.sin(phi)], color="white",
                 lw=0.9, alpha=0.85)
        ax2.text(0.93 * np.cos(phi), 0.93 * np.sin(phi), f"{p:.2f}",
                 color=INK, fontsize=6.8, ha="center", va="center",
                 rotation=np.degrees(phi) - 90,
                 bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    ax2.set_xlabel(r"ask queue  $Q_a$"); ax2.set_ylabel(r"bid queue  $Q_b$")
    ax2.set_xticks([0, 1]); ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["0", ""]); ax2.set_yticklabels(["0", ""])
    ax2.set_title("(b)  level sets of $p_{\\mathrm{up}}$ are rays", loc="left",
                  fontsize=9, pad=6)
    ax2.text(0.52, 0.13, r"$p_{\rm up}=\dfrac{2}{\pi}\arctan\dfrac{Q_b}{Q_a}$",
             fontsize=9.5, color=INK,
             bbox=dict(fc="white", ec=GRID, lw=0.5, pad=2.5))
    cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cb.set_label(r"$p_{\mathrm{up}}$", fontsize=8)
    cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=7, width=0.5)
    fig.savefig("fig1_mechanism.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- figure 2
def fig_validation():
    T = pickle.load(open("theory.pkl", "rb"))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.6))
    fig.subplots_adjust(wspace=0.42)

    ii = np.linspace(-0.995, 0.995, 400)
    imb, p = T["curves"][10]
    ax1.plot(imb, p, color=BLUE, lw=3.0, alpha=0.55, solid_capstyle="round",
             label=r"exact chain, $Q_b+Q_a=10$")
    ax1.plot(ii, arctan_law_imbalance(ii), color=INK, lw=1.2,
             ls=(0, (4.5, 2.5)), zorder=5,
             label=r"$\frac{1}{2}+\frac{2}{\pi}\arctan I$")
    mc = T["mc"]
    ax1.errorbar([(m["b"] - m["a"]) / (m["b"] + m["a"]) for m in mc],
                 [m["mc"] for m in mc],
                 yerr=[3 * m["se"] for m in mc], fmt="o", ms=4.2,
                 color="white", mec=INK, mew=0.9, ecolor=INK, elinewidth=0.9,
                 capsize=2, zorder=6, label="Monte Carlo ($\\pm3$ s.e.)")
    ax1.set_xlabel(r"imbalance $I$")
    ax1.set_ylabel(r"$p_{\mathrm{up}}$")
    ax1.set_xlim(-1.02, 1.02); ax1.set_ylim(-0.02, 1.02)
    grid(ax1)
    ax1.legend(loc="upper left", handlelength=1.6, borderpad=0.2,
               labelspacing=0.3)
    ax1.set_title("(a)  three methods agree", loc="left", fontsize=9)

    s, e = T["scales"], T["err"]
    ax2.loglog(s, e, "o-", color=BLUE, lw=1.2, ms=4.2, mfc="white", mew=1.0)
    ref = e[3] * (s / s[3]) ** -2.0
    ax2.loglog(s, ref, ls=(0, (4, 3)), color=MUTED, lw=1.0)
    ax2.text(s[6], ref[6] * 3.0, r"slope $-2$", color=MUTED, fontsize=7.5)
    ax2.set_xlabel("queue scale (units)")
    ax2.set_ylabel("mean $|$exact $-$ law$|$")
    grid(ax2)
    ax2.set_title(r"(b)  error falls as $O(n^{-2})$", loc="left", fontsize=9)

    shades = [INK, BLUE, GREEN, VERM]
    for c, (th, (imb, p)) in zip(shades, sorted(T["theta_curves"].items())):
        ax3.plot(imb, p, color=c, lw=1.4,
                 label=rf"$\theta/\lambda={th:g}$" if th else r"$\theta=0$ (the law)")
    ax3.set_xlabel(r"imbalance $I$")
    ax3.set_ylabel(r"$p_{\mathrm{up}}$")
    ax3.set_xlim(-1.02, 1.02); ax3.set_ylim(-0.02, 1.02)
    grid(ax3)
    ax3.legend(loc="upper left", handlelength=1.4, borderpad=0.2,
               labelspacing=0.28)
    ax3.set_title("(c)  cancellation flattens it", loc="left", fontsize=9)
    fig.savefig("fig2_validation.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- figure 3
def fig_empirical():
    A = pickle.load(open("analysis.pkl", "rb"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
    fig.subplots_adjust(wspace=0.34)
    ii = np.linspace(-0.995, 0.995, 400)
    law = arctan_law_imbalance(ii)

    def panel(ax, tks, title):
        ax.plot(ii, law, color=INK, lw=1.5, zorder=2, label="arctan law")
        for c, tk in zip(CAT, tks):
            if tk not in A:
                continue
            cu = A[tk]["curve"]
            ax.errorbar(cu["imb"], cu["p_emp"],
                        yerr=[cu["p_emp"] - cu["lo"], cu["hi"] - cu["p_emp"]],
                        fmt="o", ms=3.6, color=c, mfc="white", mec=c, mew=1.0,
                        ecolor=c, elinewidth=0.9, capsize=1.6, zorder=3,
                        label=f"{tk}  ($R^2={A[tk]['r2_arctan']*100:+.1f}\\%$)")
        ax.set_xlim(-1.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(r"imbalance $I$")
        grid(ax)
        ax.legend(loc="lower right", handlelength=1.3, borderpad=0.2,
                  labelspacing=0.25)
        ax.set_title(title, loc="left", fontsize=9)

    panel(axes[0], ["INTC", "MSFT"], "(a)  large tick")
    axes[0].set_ylabel(r"$P(\mathrm{next\ mid\ move\ is\ up})$")
    panel(axes[1], ["AAPL", "AMZN", "GOOG"], "(b)  small tick")

    ax = axes[2]
    cu = A["INTC"]["curve"]
    ax.errorbar(cu["imb"], cu["p_emp"],
                yerr=[cu["p_emp"] - cu["lo"], cu["hi"] - cu["p_emp"]],
                fmt="o", ms=3.6, color=INK, mfc="white", mec=INK, mew=1.0,
                ecolor=INK, elinewidth=0.9, capsize=1.6, zorder=5, label="INTC data")
    ax.plot(ii, law, color=BLUE, lw=1.5, label="arctan law (0 param)")
    ax.plot(cu["imb"], cu["p_const"], color=VERM, lw=1.5, ls=(0, (4, 2)),
            label="constant rates (3 param)")
    ax.plot(cu["imb"], cu["p_qreact"], color=GREEN, lw=1.5, ls=(0, (1.5, 1.8)),
            label=r"measured $\lambda(n),\mu(n),c(n)$")
    ax.set_xlim(-1.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"imbalance $I$")
    grid(ax)
    ax.legend(loc="lower right", handlelength=1.6, borderpad=0.2,
              labelspacing=0.25)
    ax.set_title("(c)  more parameters, worse", loc="left", fontsize=9)
    fig.savefig("fig3_empirical.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- figure 4
def fig_drift():
    W = pickle.load(open("why.pkl", "rb"))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.9), sharex="col",
                             gridspec_kw={"height_ratios": [1.5, 1]})

    for col, (tk, lab) in enumerate([("INTC", "(a)  INTC, large tick"),
                                     ("AAPL", "(b)  AAPL, small tick")]):
        d = W[tk]["drift"]
        axt, axb = axes[0, col], axes[1, col]
        for c, side in zip((BLUE, VERM), ("bid", "ask")):
            s = d[side]
            m = (s["expo"] > 15) & (s["n"] < s["n"].max())
            axt.plot(s["n"][m], s["drift"][m], "o-", color=c, lw=1.1, ms=3.0,
                     mfc="white", mew=0.9, label=f"{side} queue")
            axb.plot(s["n"][m], s["occ"][m], color=c, lw=1.2)
            axb.fill_between(s["n"][m], 0, s["occ"][m], color=c, alpha=0.13)
        axt.axhline(0, color=INK, lw=0.9)
        axt.set_ylabel(r"drift  $v(n)=\lambda-\mu-c$" if col == 0 else "")
        axt.set_title(lab, loc="left", fontsize=9)
        grid(axt); grid(axb)
        axt.legend(loc="upper right", handlelength=1.3, labelspacing=0.25)
        axb.set_ylabel("time share" if col == 0 else "")
        axb.set_xlabel("queue length $n$ (units)")
        lim = 59 if tk == "INTC" else 8
        axt.set_xlim(0, lim); axb.set_xlim(0, lim)
        axt.set_ylim(-2.2, 4.2) if tk == "INTC" else axt.set_ylim(-1.5, 3.0)
        s_ = d["bid"]; m_ = (s_["expo"] > 15) & (s_["n"] < s_["n"].max())
        cum = np.cumsum(s_["occ"][m_].to_numpy()) / s_["occ"][m_].sum()
        nn = s_["n"][m_].to_numpy()
        lo_ = nn[min(np.searchsorted(cum, 0.10), len(nn) - 1)]
        hi_ = nn[min(np.searchsorted(cum, 0.90), len(nn) - 1)]
        for a_ in (axt, axb):
            a_.axvspan(lo_, hi_, color=MUTED, alpha=0.10, lw=0, zorder=0)
        axt.text(0.5 * (lo_ + hi_), axt.get_ylim()[1] * 0.82,
                 "middle 80% of\ntime spent", ha="center", va="top",
                 fontsize=7, color=INK2)
    fig.savefig("fig4_drift.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- figure 5
def fig_sufficiency():
    W = pickle.load(open("why.pkl", "rb"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, tk in zip(axes, ("INTC", "MSFT")):
        s = W[tk]["suff"]
        s = s[s["side"] == "bid"]
        ax.plot(s["n_mid"], s["p_lose_falling"], "o-", color=VERM, lw=1.3,
                ms=4.2, mfc="white", mew=1.1, label="queue recently falling")
        ax.plot(s["n_mid"], s["p_lose_rising"], "o-", color=BLUE, lw=1.3,
                ms=4.2, mfc="white", mew=1.1, label="queue recently rising")
        for _, r in s.iterrows():
            ax.plot([r["n_mid"], r["n_mid"]],
                    [r["p_lose_rising"], r["p_lose_falling"]],
                    color=MUTED, lw=0.7, zorder=1)
        ax.set_xlabel("bid queue length $n$ (units), matched")
        ax.set_title(f"{tk}", loc="left", fontsize=9)
        grid(ax)
    axes[0].set_ylabel("$P$(price moves down next)")
    axes[0].legend(loc="upper right", handlelength=1.4, labelspacing=0.28)
    axes[1].text(0.97, 0.88,
                 "the model says these\nmust coincide",
                 transform=axes[1].transAxes, ha="right", va="top",
                 fontsize=7.5, color=INK2)
    fig.savefig("fig5_sufficiency.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_mechanism(); print("fig1 ok")
    fig_validation(); print("fig2 ok")
    fig_empirical(); print("fig3 ok")
    fig_drift(); print("fig4 ok")
    fig_sufficiency(); print("fig5 ok")
