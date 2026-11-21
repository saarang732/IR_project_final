"""Main-paper figures 4-7 and appendix figures (all data-driven)."""
from common import *
from figs_story import BITCOL
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import itertools
import scipy.stats as ss

MARK = {"M0": "o", "M1": "o", "M2": "o", "M3": "s", "BEACON": "*", "BEACON_SW": "P"}


# ---------------------------------------------------------------- helpers
def realloc(model, task, TB=1.0, p_over=None, c_over=None, rho=None):
    nc = noncore(model, task)
    E = np.array([r["energy_E_l"] for r in nc])
    c = np.array([r["c_l"] for r in nc], float)
    p = np.array([r["p_l"] for r in nc], float)
    if p_over is not None:
        p = np.full_like(p, p_over)
    if c_over is not None:
        c = np.minimum(c, c_over)
    NF = beacon_layers(model, task)["N_F"] if rho is None else rho * np.array(
        [r["c_l"] for r in nc], float).sum()
    n, mu = bose_solve(E, c, p, NF, TB=TB)
    return n, c, p, E


def mlp_bits(n):
    q = np.clip(np.round(np.clip(n, 0, 7)), 0, 7).astype(int)
    return np.array([QUANTA_TO_BITS[int(v)] for v in q])


def condensate_set(model, task):
    return {r["layer_idx"] for r in noncore(model, task) if r["n_l_continuous"] >= r["c_l"] - 0.5}


def jaccards(model):
    S = {t: condensate_set(model, t) for t in TASKS}
    js = [len(S[a] & S[b]) / max(1, len(S[a] | S[b])) for a, b in itertools.combinations(TASKS, 2)]
    k = np.mean([len(S[t]) for t in TASKS]); n = len(noncore(model, "gsm8k"))
    chance = (k * k / n) / (2 * k - k * k / n)
    return np.array(js), chance


def sub4_hist(model, cond, task):
    if cond == "M2":
        return 0.0
    if cond == "M3":
        return frac_below4(fermi_bit_hist(model, task))
    return frac_below4(beacon_bit_hist(model, task))


# ==========================================================================
# Fig 4: quality vs storage regime (4 panels)
# ==========================================================================
def fig_regime():
    fig, axes = plt.subplots(1, 4, figsize=(7.05, 1.75), gridspec_kw={"wspace": 0.32})
    for ax, m in zip(axes, MODELS):
        for cond in CONDS:
            x = storage_pct(m, cond)
            vals = [ret(m, cond, t) for t in TASKS4]
            if not np.isfinite(x) or not any(np.isfinite(vals)):
                continue
            y = float(np.nanmean(vals))
            ax.plot([x, x], [min(vals), max(vals)], color=C[cond], lw=1.0, alpha=0.45, zorder=2)
            ax.scatter([x], [y], s=70 if "BEACON" in cond else 26, marker=MARK[cond], color=C[cond],
                       edgecolor="white", lw=0.4, zorder=4)
        ax.axhline(100, color=C["grey"], lw=0.5, ls=":")
        ax.set_title(NICE_MODEL[m], loc="left", fontsize=7.6, pad=2)
        ax.set_xlim(20, 105); ax.set_ylim(15, 150)
        ax.set_xlabel("storage (% of FP16)", labelpad=1)
        if m == MODELS[0]:
            ax.set_ylabel("quality retained (%)", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
    hs = [plt.Line2D([], [], color=C[c], marker=MARK[c], ls="", ms=7 if c == "BEACON" else 4.5,
                     label=COND_LABEL_MPL[c]) for c in CONDS]
    hs.append(plt.Line2D([], [], color="#888888", lw=1.0, alpha=0.6, label="per-task range"))
    fig.legend(handles=hs, ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08),
               fontsize=6.4, handletextpad=0.3, columnspacing=1.1)
    savefig(fig, "fig_regime.pdf")


# ==========================================================================
# Fig 5: anatomy of the condensate -- universality, lever rule, task identity
# ==========================================================================
def fig_condensate():
    fig = plt.figure(figsize=(7.05, 2.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.0], wspace=0.38,
                          left=0.06, right=0.99, bottom=0.2, top=0.88)
    # (a) data collapse
    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(0.005, 3.5, 500)
    for cc, ls in [(7, "-"), (11, "--")]:
        y = np.clip(1 / np.expm1(x), 2, cc) / cc
        ax.plot(x, y, color="#999999", lw=0.9, ls=ls, zorder=1)
        ax.plot([-1.6, 0], [1, 1], color="#999999", lw=0.9, ls=ls, zorder=1)
    ax.axvspan(np.log(1 + 1 / 7), np.log(1.5), color=C["gold"], alpha=0.22, lw=0)
    ax.axvspan(-1.6, 0, color=C["BEACON"], alpha=0.06, lw=0)
    for m in MODELS:
        xs, ys = [], []
        for t in TASKS:
            a = beacon_layers(m, t)
            for r in a["per_layer"]:
                if r["is_core_layer"]:
                    continue
                xs.append((r["energy_E_l"] - a["mu"]) / a["T_B"]); ys.append(r["n_l_continuous"] / r["c_l"])
        xs = np.maximum(np.array(xs), -1.5) + np.random.default_rng(1).normal(0, 0.02, len(xs))
        ax.scatter(xs, ys, s=6, marker=MMARK[m], color=MCOL[m], alpha=0.55, lw=0, label=SHORT_MODEL[m])
    ax.set_xlim(-1.6, 3.5); ax.set_ylim(0.1, 1.12)
    ax.set_xlabel(r"$(E_\ell-\mu^\star)/T_B$  (pinned layers clipped at $-1.5$)", labelpad=1)
    ax.set_ylabel(r"$n_\ell/c_\ell$", labelpad=1)
    ax.text(0.27, 0.62, "window", rotation=90, fontsize=5.4, color="#8a6d00", ha="center")
    ax.text(-0.8, 1.04, "condensate", fontsize=5.6, color=C["BEACON"], ha="center")
    ax.text(2.4, 0.33, "floor (3-bit MLP)", fontsize=5.6, color="#666666", ha="center")
    ax.legend(frameon=False, fontsize=5.6, loc="center right", markerscale=1.8, handletextpad=0.2,
              bbox_to_anchor=(1.0, 0.62), borderpad=0.1)
    ax.set_title("(a) 20 runs, one curve", loc="left", fontsize=7.4, pad=2)

    # (b) lever rule
    ax = fig.add_subplot(gs[0, 1])
    lim = 0
    for m in MODELS:
        for t in TASKS:
            nc = noncore(m, t); NF = beacon_layers(m, t)["N_F"]
            c = np.array([r["c_l"] for r in nc], float); p = np.array([r["p_l"] for r in nc], float)
            cbar = np.median(c)
            pred = (NF - p.sum()) / (cbar - p.mean())
            obs = sum(r["n_l_continuous"] >= r["c_l"] - 0.5 for r in nc)
            jit = np.random.default_rng(hash((m, t)) % 2**32).uniform(-0.25, 0.25, 2)
            ax.scatter(pred + jit[0], obs + jit[1], s=18, marker=MMARK[m], color=MCOL[m], edgecolor="white", lw=0.3, zorder=3)
            lim = max(lim, pred, obs)
    g = np.linspace(0, lim + 2, 10)
    ax.plot(g, g, color="#999999", lw=0.7, ls=":")
    ax.fill_between(g, g - 2, g, color="#999999", alpha=0.12, lw=0)
    ax.set_xlim(4, lim + 2); ax.set_ylim(4, lim + 2)
    ax.set_xlabel(r"lever rule $(N_F-\sum p_\ell)/(c-p)$", labelpad=1)
    ax.set_ylabel("observed layers at ceiling", labelpad=1)
    ax.text(5, lim - 0.5, "budget arithmetic\nfixes how many", fontsize=5.8, color="#444444", va="top")
    ax.set_title("(b) how many condense", loc="left", fontsize=7.4, pad=2)

    # (c) which condense: Jaccard across tasks vs chance
    ax = fig.add_subplot(gs[0, 2])
    for k, m in enumerate(MODELS):
        js, ch = jaccards(m)
        ax.scatter(np.full(len(js), k) + np.random.default_rng(k).uniform(-0.12, 0.12, len(js)), js,
                   s=10, color=MCOL[m], marker=MMARK[m], alpha=0.8, lw=0)
        ax.plot([k - 0.28, k + 0.28], [js.mean()] * 2, color=MCOL[m], lw=1.6)
        ax.plot([k - 0.28, k + 0.28], [ch] * 2, color="#555555", lw=0.8, ls="--")
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT_MODEL[m] for m in MODELS], fontsize=6.0)
    ax.set_ylabel("condensate Jaccard\n(10 task pairs)", labelpad=1)
    ax.set_ylim(0, 0.9)
    ax.text(3.35, 0.83, "– – chance", fontsize=5.6, ha="right", color="#555555")
    ax.set_title("(c) the task decides which", loc="left", fontsize=7.4, pad=2)
    savefig(fig, "fig_condensate.pdf")


# ==========================================================================
# Fig 6: weakest link (single column, two rows)
# ==========================================================================
def fig_weaklink():
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 2.75), gridspec_kw={"hspace": 0.62})
    ax = axes[0]
    w = 0.19
    for k, m in enumerate(MODELS):
        d = [ret(m, "BEACON", t) - ret(m, "M2", t) for t in TASKS4]
        ax.bar(np.arange(4) + (k - 1.5) * w, d, w, color=MCOL[m], label=SHORT_MODEL[m])
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_xticks(range(4)); ax.set_xticklabels([NICE_TASK[t] for t in TASKS4], fontsize=6.6)
    ax.set_ylabel("BEACON $-$ INT4\n(retention pts)", labelpad=1)
    ax.legend(frameon=False, ncol=4, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, 1.22),
              handlelength=0.9, columnspacing=0.8)
    ax.set_title("(a) where the reallocation costs quality", loc="left", fontsize=7.4, pad=11)
    ax = axes[1]
    xs, ys = [], []
    for m in MODELS:
        for cond in ["M2", "M3", "BEACON"]:
            x = 100 * sub4_hist(m, cond, "gsm8k"); y = ret(m, cond, "gsm8k")
            xs.append(x); ys.append(y)
            ax.scatter(x, y, s=34 if cond == "BEACON" else 16, marker=MARK[cond] if cond != "M2" else "o",
                       facecolor=MCOL[m], edgecolor=C[cond] if cond != "BEACON" else "black", lw=0.7, zorder=3)
    rho, pv = ss.spearmanr(xs, ys)
    ax.set_xlabel(r"% of quantised matrices below 4 bits (GSM8K allocation)", labelpad=1)
    ax.set_ylabel("GSM8K retained (%)", labelpad=1)
    ax.text(0.97, 0.97, rf"Spearman $\rho={rho:.2f}$, $p={pv:.3f}$, $n={len(xs)}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.0)
    ax.text(12.5, 18, "Fermi on MG-30B (prunes matrices)", fontsize=5.6, color=C["M3"], va="center")
    hs = [plt.Line2D([], [], marker="o", ls="", color="#bbbbbb", mec=C["M2"], ms=4, label="INT4"),
          plt.Line2D([], [], marker="s", ls="", color="#bbbbbb", mec=C["M3"], ms=4, label="Fermi"),
          plt.Line2D([], [], marker="*", ls="", color="#bbbbbb", mec="black", ms=7, label="BEACON")]
    ax.legend(handles=hs, frameon=False, fontsize=5.8, loc="center left", bbox_to_anchor=(0.12, 0.5),
              handletextpad=0.2, ncol=3, columnspacing=0.6)
    ax.set_ylim(10, 125)
    ax.set_title("(b) the weakest link predicts reasoning loss", loc="left", fontsize=7.4, pad=2)
    savefig(fig, "fig_weaklink.pdf")
    return rho, pv, len(xs)


# ==========================================================================
# Fig 7: design space (counterfactual allocations only)
# ==========================================================================
DESIGNS = [("run: $p{=}2$, $c{=}7$, $T_B{=}1$", dict()),
           (r"$T_B=\sigma_E$", dict(TB="sigma")),
           (r"$T_B=8$", dict(TB=8.0)),
           (r"$T_B=32$", dict(TB=32.0)),
           (r"floor $p{=}3$", dict(p_over=3)),
           (r"$p{=}3$, $c{=}5$", dict(p_over=3, c_over=5))]


def design_composition():
    out = []
    for lab, kw in DESIGNS:
        tot = collections.Counter()
        for m in MODELS:
            for t in TASKS:
                kw2 = dict(kw)
                if kw2.get("TB") == "sigma":
                    nc = noncore(m, t); kw2["TB"] = float(np.std([r["energy_E_l"] for r in nc]))
                n, c, p, E = realloc(m, t, **kw2)
                b = mlp_bits(n)
                for v in b:
                    tot[int(v)] += 1.0 / len(b)
        s = sum(tot.values())
        out.append((lab, {k: v / s for k, v in tot.items()}))
    return out


def fig_design():
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.7), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.5})
    ax = axes[0]
    TBs = np.geomspace(0.25, 128, 22)
    for m in MODELS:
        f = [np.mean([np.mean(mlp_bits(realloc(m, t, TB=T)[0]) < 4) for t in TASKS]) for T in TBs]
        ax.plot(TBs, 100 * np.array(f), color=MCOL[m], lw=1.0, marker=MMARK[m], ms=1.8, label=SHORT_MODEL[m])
    ax.set_xscale("log"); ax.axvline(1, color=C["grey"], ls=":", lw=0.7)
    ax.text(0.92, 40, "run", rotation=90, ha="right", fontsize=5.4, color="#555555")
    ax.axvspan(1.3, 2.4, color=C["gold"], alpha=0.25, lw=0)
    ax.text(1.75, 80, r"$\sigma_E$", fontsize=6, ha="center", color="#8a6d00")
    ax.set_xlabel(r"temperature $T_B$", labelpad=1)
    ax.set_ylabel("% layers, MLP < 4 bit", labelpad=1)
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, fontsize=5.0, loc="lower left", handlelength=1.0, borderpad=0.1)
    ax.set_title("(a) temperature is a weak knob", loc="left", fontsize=7.0, pad=2)

    ax = axes[1]
    comp = design_composition()
    lev = [3, 4, 5, 6, 8]
    for i, (lab, d) in enumerate(comp):
        left = 0
        for b in lev:
            v = 100 * d.get(b, 0)
            ax.barh(i, v, left=left, color=BITCOL[b], height=0.72, lw=0.2, ec="white")
            left += v
    ax.set_yticks(range(len(comp))); ax.set_yticklabels([c[0] for c in comp], fontsize=5.6)
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% non-core layers", labelpad=1)
    hs = [Rectangle((0, 0), 1, 1, fc=BITCOL[b]) for b in lev]
    ax.legend(hs, [str(b) for b in lev], ncol=5, frameon=False, fontsize=5.4, loc="upper center",
              bbox_to_anchor=(0.45, -0.28), handlelength=0.8, columnspacing=0.5, handletextpad=0.2)
    ax.set_title("(b) same budget, other knobs", loc="left", fontsize=7.0, pad=2)
    savefig(fig, "fig_design.pdf")
    return comp


# ==========================================================================
# Appendix figures
# ==========================================================================
def fig_app_evidence():
    keys = ["U", "R", "I", "N", "D"]
    fig, axes = plt.subplots(1, 4, figsize=(7.05, 1.75), gridspec_kw={"wspace": 0.25})
    out = {}
    for ax, m in zip(axes, MODELS):
        Cs = []
        for t in TASKS:
            pl = noncore(m, t)
            Z = np.vstack([np.array([r["evidence"][k] for r in pl], float) for k in keys])
            Cs.append(np.corrcoef(Z))
        Cm = np.mean(Cs, 0); out[m] = Cm
        ax.imshow(Cm, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels(keys, fontsize=6.5); ax.set_yticklabels(keys if m == MODELS[0] else [], fontsize=6.5)
        for a in range(5):
            for b in range(5):
                ax.text(b, a, f"{Cm[a,b]:.2f}", ha="center", va="center", fontsize=5.2,
                        color="white" if abs(Cm[a, b]) > .6 else "#222222")
        ax.set_title(NICE_MODEL[m], loc="left", fontsize=7.4, pad=2)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    savefig(fig, "fig_app_evidence.pdf")
    return out


def fig_app_anneal():
    ms = ["llama-3_1-8b", "qwen-2.5-7b", "mistral-7b"]
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 2.9), gridspec_kw={"hspace": 0.55, "wspace": 0.28})
    cols = ["#3f6fa6", "#138a7a", "#e07b39", "#a3195b", "#8a8a3c"]
    for j, m in enumerate(ms):
        au = load(m, "M3", audit=True)["m3"]
        for t, col in zip(TASKS, cols):
            log = au[t]["cooling_log"]
            axes[0, j].plot([r["step"] for r in log], [r["mean_thermal_bits"] for r in log], color=col, lw=0.9,
                            label=NICE_TASK[t])
            base = log[0]["baseline_loss"]
            axes[1, j].plot([r["step"] for r in log], [r["trial_loss"] - base for r in log], color=col, lw=0.9)
        axes[1, j].axhline(0.3, color=C["accent"], ls="--", lw=0.8)
        axes[1, j].set_ylim(-0.6, 1.6)
        axes[0, j].set_title(NICE_MODEL[m], loc="left", fontsize=7.4, pad=2)
        axes[1, j].set_xlabel("annealing step", labelpad=1)
    axes[0, 0].set_ylabel("mean bits (thermal)", labelpad=1)
    axes[1, 0].set_ylabel(r"$\Delta$ calib. loss (nats)", labelpad=1)
    axes[1, 0].text(0.5, 0.36, r"tolerance $\tau=0.3$", fontsize=5.8, color=C["accent"])
    axes[0, 2].legend(frameon=False, fontsize=5.6, loc="lower left", handlelength=1.0)
    savefig(fig, "fig_app_anneal.pdf")


def fig_app_taskheat():
    fig, axes = plt.subplots(4, 1, figsize=(7.05, 3.6), gridspec_kw={"hspace": 0.7})
    cmap = LinearSegmentedColormap.from_list("bec", ["#f7f2f5", C["BEACON"]])
    for ax, m in zip(axes, MODELS):
        layers = [r["layer_idx"] for r in beacon_layers(m, "gsm8k")["per_layer"]]
        M = np.array([[np.nan if r["is_core_layer"] else r["n_l_continuous"] / r["c_l"]
                       for r in beacon_layers(m, t)["per_layer"]] for t in TASKS])
        im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                       extent=[min(layers) - .5, max(layers) + .5, len(TASKS) - .5, -.5])
        ax.set_yticks(range(5)); ax.set_yticklabels([NICE_TASK[t] for t in TASKS], fontsize=5.8)
        ax.set_title(NICE_MODEL[m] + "  (white = protected core)", loc="left", fontsize=7.2, pad=2)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    axes[-1].set_xlabel("layer index")
    cb = fig.colorbar(im, ax=axes, pad=0.01, fraction=0.02); cb.set_label(r"$n_\ell/c_\ell$", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    savefig(fig, "fig_app_taskheat.pdf")


def fig_app_pareto():
    fig, axes = plt.subplots(4, 5, figsize=(7.05, 5.0), gridspec_kw={"hspace": 0.6, "wspace": 0.45})
    for i, m in enumerate(MODELS):
        for j, t in enumerate(TASKS):
            ax = axes[i, j]
            for cond in CONDS:
                v = TAB[m][(cond, t)]
                if not np.isfinite(v[0]):
                    continue
                ax.scatter(v[1], v[0], s=46 if "BEACON" in cond else 18, marker=MARK[cond], color=C[cond],
                           edgecolor="white", lw=0.4, zorder=3)
            ax.axhline(TAB[m][("M0", t)][0], color=C["M0"], lw=0.5, ls=":")
            ax.tick_params(labelsize=5.6)
            if i == 0:
                ax.set_title(NICE_TASK[t], fontsize=7.4, pad=2)
            if j == 0:
                ax.set_ylabel(SHORT_MODEL[m], fontsize=7)
            if i == 3:
                ax.set_xlabel("GB", fontsize=6.5, labelpad=1)
    hs = [plt.Line2D([], [], color=C[c], marker=MARK[c], ls="", ms=7 if "BEACON" in c else 4,
                     label=COND_LABEL_MPL[c]) for c in CONDS]
    fig.legend(handles=hs, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.95), fontsize=6.8)
    savefig(fig, "fig_app_pareto.pdf")
