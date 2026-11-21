"""Main-paper figures for the ACL version of BEACON (all data-driven)."""
from common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
import itertools

BITCOL = {0: "#2b2b2b", 2: "#f3d9c6", 3: "#f1b48c", 4: "#9cb8d1", 5: "#6d97c2",
          6: "#3f6fa6", 8: "#a3195b", 16: "#3d3d3d"}


# ==========================================================================
# Figure 1: method overview, drawn from a real run (Qwen2.5-7B / GSM8K)
# ==========================================================================
def fig_overview(model="qwen-2.5-7b", task="gsm8k"):
    a = beacon_layers(model, task)
    pl = a["per_layer"]; mu = a["mu"]; TB = a["T_B"]
    L = np.array([r["layer_idx"] for r in pl])
    core = np.array([r["is_core_layer"] for r in pl])
    E = np.array([r["energy_E_l"] for r in pl])
    q = np.array([r["n_l_quanta"] for r in pl]); c = np.array([r["c_l"] for r in pl])
    p = np.array([r["p_l"] for r in pl])
    fate = np.where(core, "core", np.where(q >= c, "cond", np.where(q <= p, "floor", "trans")))
    FC = {"core": C["accent"], "cond": C["BEACON"], "trans": C["gold"], "floor": "#f1b48c"}

    fig = plt.figure(figsize=(7.05, 2.25))
    xs = [0.0, 0.215, 0.425, 0.635, 0.845]
    W = [0.15, 0.15, 0.15, 0.15, 0.15]
    y0, h = 0.30, 0.52
    titles = ["(1) task calibration", "(2) gated evidence", "(3) energy landscape",
              r"(4) Bose law, shared $\mu^\star$", "(5) packed bit map"]

    # (1) calibration: stacked "documents" + gate on a block
    ax = fig.add_axes([xs[0], y0 - 0.06, W[0], h + 0.06]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for k in range(4):
        ax.add_patch(FancyBboxPatch((0.06 + 0.06 * k, 0.62 - 0.065 * k), 0.50, 0.30,
                     boxstyle="round,pad=0.01,rounding_size=0.03",
                     fc="white", ec="#777777", lw=0.6, zorder=3 + k))
        for j in range(4):
            ax.plot([0.11 + 0.06 * k, 0.50 + 0.06 * k - 0.1 * (j == 3)],
                    [0.85 - 0.065 * k - 0.055 * j] * 2, color="#bbbbbb", lw=0.6, zorder=4 + k)
    ax.text(0.50, 0.29, r"64 samples $\mathcal{D}_t$ in the" + "\ntask's own prompt format", ha="center", va="center",
            fontsize=6.0, color="#333333")
    ax.add_patch(FancyBboxPatch((0.04, 0.02), 0.92, 0.14, boxstyle="round,pad=0.01",
                 fc=C["light"], ec=C["BEACON"], lw=0.6))
    ax.text(0.50, 0.09, r"gate $\tilde h_\ell=g_\ell h_\ell$; 12 fwd/bwd", ha="center", va="center",
            fontsize=5.9, color=C["BEACON"])
    ax.set_title(titles[0], loc="left", fontsize=7.4, pad=2)

    # (2) evidence signals across depth (standardised)
    ax = fig.add_axes([xs[1], y0, W[1], h])
    keys = ["U", "R", "I", "N", "D"]
    cols = ["#3f6fa6", "#138a7a", "#e07b39", "#a3195b", "#8a8a3c"]
    for k, col in zip(keys, cols):
        v = np.array([r["evidence"][k] for r in pl], float)
        z = (v - v.mean()) / (v.std() + 1e-8)
        ax.plot(L, z, color=col, lw=0.8, label=k)
    ax.set_xlabel("layer", labelpad=1); ax.set_ylabel("z-score", labelpad=0)
    ax.legend(frameon=False, ncol=5, fontsize=5.6, handlelength=0.8, columnspacing=0.5,
              loc="upper center", bbox_to_anchor=(0.5, 1.04), handletextpad=0.25)
    ax.set_ylim(-2.4, 6.0)
    ax.set_title(titles[1], loc="left", fontsize=7.4, pad=2)

    # (3) energy with mu*
    ax = fig.add_axes([xs[2], y0, W[2], h])
    ax.bar(L, E, color=[FC[f] for f in fate], width=0.82, lw=0)
    ax.axhline(mu, color=C["accent"], lw=0.9, ls="--")
    ax.text(L.max() * 0.30, mu - 0.3, r"$\mu^\star$", color=C["accent"], fontsize=7, va="top")
    ax.axhline(0, color="#cccccc", lw=0.5)
    ax.set_xlabel("layer", labelpad=1); ax.set_ylabel(r"$E_\ell$", labelpad=0)
    ax.text(0.03, 0.97, "low $E$ = deserving", transform=ax.transAxes, fontsize=5.6, va="top", color="#555555")
    ax.set_title(titles[2], loc="left", fontsize=7.4, pad=2)

    # (4) occupancy law with the measured layers on it
    ax = fig.add_axes([xs[3], y0, W[3], h])
    x = np.linspace(0.02, 3.2, 400)
    ax.plot(x, 1 / np.expm1(x), color="#bbbbbb", lw=0.9, zorder=1)
    ax.axvspan(-1.6, 0, color=C["BEACON"], alpha=0.07, lw=0)
    nc = ~core
    xx = (E[nc] - mu) / TB
    yy = np.array([r["n_l_continuous"] for r in pl])[nc]
    xx_plot = np.maximum(xx, -1.5)
    ax.axvspan(np.log(1 + 1 / 7.0), np.log(1 + 1 / 2.0), color=C["gold"], alpha=0.22, lw=0)
    ax.axhline(7, color=C["grey"], lw=0.5, ls="--"); ax.axhline(2, color=C["grey"], lw=0.5, ls=":")
    ax.scatter(xx_plot, yy, s=10, c=[FC[f] for f in fate[nc]], edgecolor="white", lw=0.3, zorder=3)
    ax.set_xlim(-1.6, 3.2); ax.set_ylim(0, 9.4)
    ax.text(-0.8, 7.45, "pinned", fontsize=5.4, ha="center", color=C["BEACON"])
    ax.text(3.15, 2.35, r"floor $p_\ell$", fontsize=5.4, ha="right", color="#666666")
    ax.text(3.15, 7.45, r"ceiling $c_\ell$", fontsize=5.4, ha="right", color="#666666")
    ax.set_xlabel(r"$(E_\ell-\mu^\star)/T_B$", labelpad=1); ax.set_ylabel(r"quanta $n_\ell$", labelpad=0)
    ax.set_title(titles[3], loc="left", fontsize=7.4, pad=2)
    ax.text(1.65, 4.6, r"$\sum_\ell n_\ell = N_F$" + f" = {a['N_F']:.0f}", fontsize=5.8,
            ha="center", color="#333333")

    # (5) bit map: layers x projections
    ax = fig.add_axes([xs[4], y0, W[4], h])
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    M = np.zeros((len(projs), len(pl)))
    for j, r in enumerate(pl):
        for i, pr in enumerate(projs):
            vals = [b for nm, b in r["assigned_bits_per_proj"].items() if nm.endswith(pr)]
            M[i, j] = vals[0] if vals else np.nan
    levels = [2, 3, 4, 5, 6, 8, 16]
    cmap = ListedColormap([BITCOL[l] for l in levels])
    norm = BoundaryNorm([1.5, 2.5, 3.5, 4.5, 5.5, 7, 12, 20], cmap.N)
    ax.imshow(M, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_yticks(range(len(projs))); ax.set_yticklabels(["q", "k", "v", "o", "gate", "up", "down"], fontsize=5.6)
    ax.set_xlabel("layer", labelpad=1)
    ax.tick_params(axis="y", length=0, pad=1)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_title(titles[4], loc="left", fontsize=7.4, pad=2)
    gb = TAB[model][("BEACON", task)][1]; fp = TAB[model][("BEACON", task)][3]
    ax.text(1.0, 1.13, f"{gb:.2f} GB ({100*gb/fp:.0f}% of FP16)", transform=ax.transAxes,
            ha="right", fontsize=5.8, color="#333333")

    handles = [Rectangle((0, 0), 1, 1, fc=BITCOL[b], ec="none") for b in [3, 4, 5, 8, 16]]
    fig.legend(handles, ["3-bit", "4-bit", "5-bit", "8-bit", "16-bit"], ncol=5, frameon=False,
               fontsize=5.8, loc="lower right", bbox_to_anchor=(1.0, -0.01), handlelength=0.9,
               columnspacing=0.6, handletextpad=0.3)
    fh = [Rectangle((0, 0), 1, 1, fc=FC[k], ec="none") for k in ["cond", "trans", "floor", "core"]]
    fig.legend(fh, ["condensate (pinned at ceiling)", "transition window", "floor", "protected core"], ncol=4,
               frameon=False, fontsize=5.8, loc="lower left", bbox_to_anchor=(0.17, -0.01),
               handlelength=0.9, columnspacing=0.8, handletextpad=0.3)
    for k in range(4):
        x0 = xs[k] + W[k] + 0.003; x1 = x0 + 0.016
        fig.patches.append(FancyArrowPatch((x0, y0 + h * 0.5), (x1, y0 + h * 0.5),
                           transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7,
                           color="#555555", lw=0.9))
    fig.text(0.0, 0.975, f"BEACON on a real run — {NICE_MODEL[model]}, {NICE_TASK[task]} calibration "
             r"($\rho=0.5$, $T_B=1$); every panel is read from the run's audit log", fontsize=7.0, color="#222222")
    savefig(fig, "fig_overview.pdf")


# ==========================================================================
# Figure 2: occupancy laws (single column)
# ==========================================================================
def fig_laws():
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.45), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    x = np.linspace(-3, 4, 1200)
    ax.plot(x, 7.0 / (np.exp(x) + 1.0), "-", color=C["M3"], label="Fermi–Dirac")
    xs_ = x[x > 0]
    ax.plot(xs_, np.minimum(1.0 / np.expm1(xs_), 7.8), "-", color=C["BEACON"], label="Bose–Einstein")
    ax.axhline(7, color=C["grey"], lw=0.5, ls="--")
    ax.text(-2.9, 7.25, r"ceiling $c_\ell$", color=C["grey"], fontsize=5.8, ha="left")
    ax.annotate("bounded:\nsaturates alone", xy=(-1.6, 5.7), xytext=(-2.9, 1.2), fontsize=5.6,
                color=C["M3"], arrowprops=dict(arrowstyle="->", color=C["M3"], lw=0.5))
    ax.annotate("pole: absorbs\nthe budget", xy=(0.17, 5.6), xytext=(0.9, 6.0), fontsize=5.6,
                color=C["BEACON"], arrowprops=dict(arrowstyle="->", color=C["BEACON"], lw=0.5))
    ax.set_xlim(-3, 4); ax.set_ylim(0, 8.4)
    ax.set_xlabel(r"$(E_\ell-\mu)/T$", labelpad=1); ax.set_ylabel(r"occupancy $n_\ell$", labelpad=1)
    ax.set_title("(a) two laws", loc="left", fontsize=7.5, pad=2)
    ax.text(1.25, 1.75, "Fermi–Dirac", color=C["M3"], fontsize=6.0)
    ax.text(0.55, 3.9, "Bose–Einstein", color=C["BEACON"], fontsize=6.0)

    ax = axes[1]
    rng = np.random.default_rng(0)
    E = np.sort(rng.normal(0, 1.0, 40))
    base, _ = bose_solve(E, 7.0, 2.0, 140.0)
    pert = E.copy(); pert[24:30] -= 2.2
    new, _ = bose_solve(pert, 7.0, 2.0, 140.0)
    i = np.arange(len(E))
    ax.step(i, base, where="mid", color=C["BEACON"], lw=1.0, label=r"$\boldsymbol{E}$")
    ax.step(i, new, where="mid", color=C["accent"], lw=1.0, ls="--", label=r"$\boldsymbol{E}'$: 6 layers lowered")
    ax.fill_between(i, base, new, step="mid", where=new < base, color=C["M3"], alpha=0.25, lw=0)
    ax.fill_between(i, base, new, step="mid", where=new > base, color=C["accent"], alpha=0.2, lw=0)
    ax.set_xlabel(r"layer (sorted by $E_\ell$)", labelpad=1); ax.set_ylabel(r"quanta $n_\ell$", labelpad=1)
    ax.set_ylim(0, 10.5)
    ax.text(36.8, 4.2, r"$\Sigma\, n_\ell = 140$" + "\nin both", fontsize=5.6, ha="center")
    ax.set_title("(b) competition", loc="left", fontsize=7.5, pad=2)
    ax.legend(frameon=False, loc="upper right", fontsize=5.4, handlelength=1.3,
              bbox_to_anchor=(1.04, 1.02), borderpad=0.1)
    savefig(fig, "fig_laws.pdf")


# ==========================================================================
# Figure 3: two ways for Fermi-Dirac to fail + budget drift + cost
# ==========================================================================
def fig_fermi():
    fig = plt.figure(figsize=(7.05, 2.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.42,
                          left=0.06, right=0.99, bottom=0.2, top=0.86)
    # (a) stacked bit spectra per model, Fermi vs BEACON
    ax = fig.add_subplot(gs[0, 0])
    lev = [0, 2, 3, 4, 5, 6, 8]
    xpos = []; labels = []
    for k, m in enumerate(MODELS):
        for j, (cond, hf) in enumerate([("M3", fermi_bit_hist), ("BEACON", beacon_bit_hist)]):
            h = hf(m); tot = sum(h.values()); x = k * 2.6 + j * 1.05
            bottom = 0
            for b in lev:
                v = 100 * h.get(b, 0) / tot
                ax.bar(x, v, 0.9, bottom=bottom, color=BITCOL[b], lw=0.25, ec="white")
                bottom += v
            xpos.append(x); labels.append("F" if cond == "M3" else "B")
            if cond == "M3" and m == "museglimmer-30b":
                ax.annotate("saturate-\nor-prune", xy=(x - 0.3, 92), xytext=(x + 0.25, 106),
                            fontsize=5.6, color=C["M3"], ha="left",
                            arrowprops=dict(arrowstyle="->", color=C["M3"], lw=0.5))
            if cond == "M3" and m == "mistral-7b":
                ax.annotate("sink-to-\nfloor", xy=(x - 0.3, 30), xytext=(x - 2.0, 106),
                            fontsize=5.6, color=C["M3"], ha="left",
                            arrowprops=dict(arrowstyle="->", color=C["M3"], lw=0.5))
        ax.text(k * 2.6 + 0.52, -16, SHORT_MODEL[m], ha="center", fontsize=6.2)
    ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=6)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_ylim(0, 120); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"% of quantised matrices", labelpad=1)
    ax.set_title("(a) bit spectra, pooled over 5 tasks (F = Fermi, B = BEACON)", loc="left", fontsize=7.2, pad=2)
    hs = [Rectangle((0, 0), 1, 1, fc=BITCOL[b]) for b in lev]
    ax.legend(hs, ["0 (pruned)", "2", "3", "4", "5", "6", "8"], ncol=7, frameon=False, fontsize=5.3,
              loc="upper center", bbox_to_anchor=(0.5, -0.17), handlelength=0.8, columnspacing=0.5,
              handletextpad=0.25)

    # (b) budget drift: storage per task as % of FP16
    ax = fig.add_subplot(gs[0, 1])
    for k, m in enumerate(MODELS):
        for j, cond in enumerate(["M3", "BEACON"]):
            v = [100 * TAB[m][(cond, t)][1] / TAB[m][(cond, t)][3] for t in TASKS]
            y = k + (0.17 if cond == "M3" else -0.17)
            ax.plot([min(v), max(v)], [y, y], color=C[cond], lw=2.6, alpha=0.35, solid_capstyle="round")
            ax.scatter(v, [y] * len(v), s=9, color=C[cond], zorder=3, edgecolor="white", lw=0.3)
            if cond == "M3":
                ax.text(max(v) + 1.0, y, f"\u00d7{max(v)/min(v):.2f}", fontsize=5.6, va="center", color=C["M3"])
            else:
                ax.text(max(v) + 1.0, y, f"\u00d7{max(v)/min(v):.3f}", fontsize=5.6, va="center", color=C["BEACON"])
    ax.set_yticks(range(4)); ax.set_yticklabels([SHORT_MODEL[m] for m in MODELS], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("storage (% of FP16), one dot per task", labelpad=1)
    ax.set_xlim(24, 66)
    ax.set_title("(b) budget drift across tasks", loc="left", fontsize=7.2, pad=2)
    ax.legend(handles=[plt.Line2D([], [], color=C["M3"], marker="o", ls="", ms=3, label="Fermi"),
                       plt.Line2D([], [], color=C["BEACON"], marker="o", ls="", ms=3, label="BEACON")],
              frameon=False, fontsize=5.8, loc="lower right", handletextpad=0.2, borderpad=0.1)

    # (c) annealing staircase: mean thermal bits vs step (GSM8K)
    ax = fig.add_subplot(gs[0, 2])
    for m in ["llama-3_1-8b", "qwen-2.5-7b", "mistral-7b"]:
        au = load(m, "M3", audit=True)
        if au is None:
            continue
        log = au["m3"]["gsm8k"]["cooling_log"]
        ax.plot([r["step"] for r in log], [r["mean_thermal_bits"] for r in log], color=MCOL[m],
                lw=1.0, marker=MMARK[m], ms=2.0, label=SHORT_MODEL[m])
        acc, rej = log[-2], log[-1]
        ax.scatter([acc["step"]], [acc["mean_thermal_bits"]], s=28, facecolor="none",
                   edgecolor=MCOL[m], lw=0.9, zorder=4)
        ax.scatter([rej["step"]], [rej["mean_thermal_bits"]], s=14, marker="x",
                   color=MCOL[m], lw=0.8, zorder=4)
    ax.set_xlabel("annealing step", labelpad=1); ax.set_ylabel("mean bits (thermal set)", labelpad=1)
    ax.set_ylim(2.5, 8.6)
    ax.text(0.3, 2.75, "all layers hold at the ceiling,\nthen fall together; the stop rule\n($\\times$ rejected, $\\bigcirc$ accepted)\nis what sets the budget",
            fontsize=5.5, color="#444444", va="bottom")
    ax.set_title("(c) annealing moves all layers at once", loc="left", fontsize=7.2, pad=2)
    ax.legend(frameon=False, fontsize=5.6, loc="lower left", bbox_to_anchor=(0.0, 0.42), handlelength=1.2, borderpad=0.1)
    savefig(fig, "fig_fermi.pdf")
