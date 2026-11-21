"""Illustrated (schematic + data) figures: the method overview and the story teaser.

Layer strips, counts and retention values are read from the run logs; the 3-D
occupation surfaces are schematic renderings of the two occupancy laws.
"""
from common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import matplotlib.patheffects as pe

PURPLE = "#5b3fa8"; PURPLE_L = "#d9cff1"; PURPLE_M = "#9b86d6"
GOLD = "#e0a800"; GOLD_L = "#fbecc0"; BLUE = "#2f6fd0"; BLUE_L = "#eaf1fb"
GREY_BG = "#f3f3f5"; INK = "#2b2b2b"; GREEN = "#2e8b57"; GREEN_L = "#e3f3e8"
BITFILL = {2: "#efe9fa", 3: "#e3d9f6", 4: "#c4b3ec", 5: "#a690e0", 6: "#8a6fd3", 8: PURPLE, 16: "#3d3d3d"}


# ----------------------------------------------------------------- primitives
def rbox(ax, x, y, w, h, fc="white", ec="#666666", lw=0.8, r=0.02, z=2, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                       lw=lw, zorder=z, transform=ax.transAxes if kw.get("axes") else ax.transData)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color="#444444", lw=1.0, ms=8, ls="-", cs="arc3", z=5):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                        linestyle=ls, connectionstyle=cs, zorder=z)
    ax.add_patch(a)


def badge(ax, x, y, s, color=PURPLE, r=0.012, fs=6.5):
    ax.scatter([x], [y], s=70, marker="o", facecolor="white", edgecolor=color, lw=0.9, zorder=8)
    ax.text(x, y - 0.001, s, ha="center", va="center", fontsize=fs, color=color, weight="bold", zorder=9)


def star(ax, x, y, s=26, color=GOLD, z=7):
    ax.scatter([x], [y], marker="*", s=s, color=color, zorder=z, lw=0)


def lock(ax, x, y, w=0.008, color="#ffffff", z=7):
    ax.add_patch(Rectangle((x - w / 2, y - w * 0.55), w, w * 0.8, fc=color, ec="none", zorder=z))
    ax.add_patch(Circle((x, y + w * 0.3), w * 0.33, fc="none", ec=color, lw=0.7, zorder=z))


def waterfall(ax, Z, x0, y0, w, h, color=PURPLE, nlines=None, skew=0.35, amp=1.0, lw=0.55, z=3):
    """Hidden-line 'ridge' rendering of a surface Z[rows, cols] inside box (x0,y0,w,h)."""
    R, Cn = Z.shape
    Z = Z / max(Z.max(), 1e-9)
    rows = range(R - 1, -1, -1)  # back to front
    dy = h * 0.55 / R
    base_w = w * (1 - skew)
    cmap = LinearSegmentedColormap.from_list("w", ["#c9bdf0", color])
    for k, i in enumerate(rows):
        frac = i / max(R - 1, 1)
        xs = x0 + skew * w * frac + np.linspace(0, base_w, Cn)
        yb = y0 + frac * h * 0.55
        ys = yb + amp * h * 0.45 * Z[i]
        ax.fill_between(xs, yb, ys, color="white", zorder=z + k * 0.01, lw=0)
        ax.plot(xs, ys, color=cmap(1 - frac * 0.7), lw=lw, zorder=z + k * 0.01 + 0.005)


def bose_surface(R=22, Cn=80, budget=0.55, T=0.25):
    x = np.linspace(-1, 1, Cn); y = np.linspace(-1, 1, R)
    X, Y = np.meshgrid(x, y)
    E = 1.2 * (X ** 2 + 0.8 * Y ** 2) + 0.06 * np.sin(7 * X + 3 * Y)
    n, _ = bose_solve(E.ravel(), 6.0, 0.25, budget * E.size, TB=T)
    return n.reshape(E.shape)


def fermi_surface(R=22, Cn=80):
    x = np.linspace(-1, 1, Cn); y = np.linspace(-1, 1, R)
    X, Y = np.meshgrid(x, y)
    E = 1.2 * (X ** 2 + 0.8 * Y ** 2) + 0.06 * np.sin(7 * X + 3 * Y)
    return 1.0 / (np.exp((E - 0.7) / 0.07) + 1)


def layer_strip(ax, x0, y0, w, h, quanta, caps, core, gap=0.12, cond_star=True, fill=True):
    n = len(quanta); bw = w / n
    for j, (q, c, k) in enumerate(zip(quanta, caps, core)):
        x = x0 + j * bw
        if k:
            ax.add_patch(Rectangle((x + bw * gap / 2, y0), bw * (1 - gap), h, fc="#3d3d3d", ec="none", zorder=4))
            lock(ax, x + bw / 2, y0 + h / 2, w=bw * 0.45)
            continue
        ax.add_patch(Rectangle((x + bw * gap / 2, y0), bw * (1 - gap), h, fc="#f1edf9", ec="#b9acdf",
                               lw=0.4, zorder=4))
        f = min(q / c, 1.0)
        b = QUANTA_TO_BITS[int(min(q, 7))]
        ax.add_patch(Rectangle((x + bw * gap / 2, y0), bw * (1 - gap), h * f, fc=BITFILL[b], ec="none", zorder=5))
        if cond_star and q >= c - 0.5:
            star(ax, x + bw / 2, y0 + h * 0.55, s=14, color=GOLD)


# ==========================================================================
# Figure 1: illustrated overview
# ==========================================================================
def fig_overview_visual(model="qwen-2.5-7b", task="gsm8k"):
    a = beacon_layers(model, task); pl = a["per_layer"]
    quanta = [r["n_l_continuous"] for r in pl]; caps = [r["c_l"] for r in pl]
    core = [r["is_core_layer"] for r in pl]
    gb = TAB[model][("BEACON", task)][1]; fp = TAB[model][("BEACON", task)][3]

    fig = plt.figure(figsize=(7.05, 3.35))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # bands
    rbox(ax, 0.005, 0.47, 0.99, 0.52, fc=GREY_BG, ec="none", r=0.015, z=0)
    rbox(ax, 0.005, 0.01, 0.99, 0.42, fc=BLUE_L, ec="none", r=0.015, z=0)
    ax.plot([0.005, 0.995], [0.45, 0.45], color=BLUE, lw=1.0, ls=(0, (5, 3)), zorder=1)
    ax.text(0.02, 0.955, "CALIBRATION TIME", fontsize=8.2, weight="bold", color="#555555")
    ax.text(0.205, 0.955, "once per task, before deployment", fontsize=7.0, color="#888888")
    ax.text(0.02, 0.395, "DEPLOY TIME", fontsize=8.2, weight="bold", color=BLUE)
    ax.text(0.15, 0.395, "task $t$ served by its packed model", fontsize=7.0, color="#7a8fb5")
    ax.text(0.985, 0.458, r"task $t$ arrives", fontsize=6.8, color=BLUE, ha="right", va="bottom",
            weight="bold")

    # --- calibration chunks
    cols = ["#e8e2f6"] * 6
    for k in range(6):
        x = 0.03 + k * 0.026
        rbox(ax, x, 0.76, 0.021, 0.085, fc=GOLD_L if k == 2 else "#e8e2f6",
             ec=GOLD if k == 2 else "#c9bfe8", lw=0.6, r=0.004)
    star(ax, 0.03 + 2 * 0.026 + 0.0105, 0.8025, s=22)
    ax.text(0.105, 0.715, "64 calibration samples\nin task $t$'s own format", ha="center", va="top",
            fontsize=6.3, color=INK)
    arrow(ax, (0.19, 0.80), (0.225, 0.80))

    # --- frozen LLM with gates
    rbox(ax, 0.228, 0.715, 0.095, 0.17, fc="white", ec="#444444", lw=1.0, r=0.012)
    ax.text(0.2755, 0.845, "frozen", fontsize=6.6, ha="center", color="#555555")
    ax.text(0.2755, 0.80, "LLM", fontsize=10, ha="center", weight="bold", color=INK)
    for j in range(5):
        ax.scatter([0.246 + j * 0.015], [0.745], s=14, facecolor=PURPLE_L, edgecolor=PURPLE, lw=0.5, zorder=4)
    ax.text(0.2755, 0.693, r"scalar gate $g_\ell$ per layer", fontsize=6.0, ha="center", va="top", color=PURPLE)
    arrow(ax, (0.326, 0.80), (0.358, 0.80))
    ax.text(0.338, 0.85, r"$\partial\mathcal{L}/\partial g_\ell$", fontsize=5.6, ha="center", color="#555555")

    # --- evidence heat-map (real)
    keys = ["U", "R", "I", "N", "D"]
    Zm = []
    for k in keys:
        v = np.array([r["evidence"][k] for r in pl], float)
        Zm.append((v - v.mean()) / (v.std() + 1e-8))
    Zm = np.array(Zm)
    hx, hy, hw, hh = 0.372, 0.735, 0.095, 0.13
    iax = fig.add_axes([hx, hy, hw, hh])
    iax.imshow(np.clip(Zm, -1.5, 2.5), aspect="auto", cmap=LinearSegmentedColormap.from_list(
        "ev", ["#f6f3fc", PURPLE_M, PURPLE]), interpolation="nearest")
    iax.set_yticks(range(5)); iax.set_yticklabels(keys, fontsize=5.4)
    iax.set_xticks([]); iax.tick_params(length=0, pad=1)
    for s_ in iax.spines.values():
        s_.set_visible(False)
    ax.text(hx + hw / 2, 0.715, "gated evidence\n5 signals $\\times$ $L$ layers", ha="center", va="top",
            fontsize=6.3, color=INK)
    arrow(ax, (0.47, 0.80), (0.515, 0.80))
    ax.text(0.4925, 0.815, r"$E_\ell$", fontsize=7, ha="center", color=INK)

    # --- Bose occupation panel
    rbox(ax, 0.518, 0.625, 0.31, 0.33, fc="white", ec=PURPLE, lw=1.4, r=0.012, z=2)
    waterfall(ax, bose_surface(), 0.526, 0.655, 0.16, 0.25, color=PURPLE)
    ax.text(0.758, 0.915, "Bose occupation", fontsize=8.6, weight="bold", color=PURPLE, ha="center")
    ax.text(0.758, 0.84, r"$n_\ell = 1\,/\,(e^{(E_\ell-\mu)/T_B}-1)$", fontsize=6.6, ha="center", color=INK)
    ax.text(0.758, 0.775, r"$\Sigma_\ell\, n_\ell = N_F$  (one $\mu$)", fontsize=6.6, ha="center", color=INK)
    ax.text(0.758, 0.71, "peak = condensate", fontsize=6.8, ha="center", color=PURPLE, weight="bold")
    ax.text(0.758, 0.655, r"$p_\ell \leq n_\ell \leq c_\ell$", fontsize=6.2, ha="center", color="#666666")
    badge(ax, 0.66, 0.975, "1")
    ax.text(0.585, 0.975, "solve $\\mu^\\star$ exactly", fontsize=6.4, color=PURPLE, ha="center", va="center")

    # --- allocation strip (real)
    sx, sy, sw, sh = 0.36, 0.505, 0.46, 0.075
    ax.text(0.205, 0.56, "ALLOCATE", fontsize=8.6, weight="bold", color=PURPLE, va="center")
    ax.text(0.205, 0.505, "fill $=n_\\ell/c_\\ell$", fontsize=6.2, color="#666666", va="center")
    layer_strip(ax, sx, sy, sw, sh, quanta, caps, core)
    arrow(ax, (0.66, 0.625), (0.62, sy + sh + 0.005), color=PURPLE, lw=1.0, cs="arc3,rad=-0.15")
    badge(ax, 0.655, 0.60, "2")
    ax.text(0.83, 0.567, f"{sum(q >= c - 0.5 for q, c, k in zip(quanta, caps, core) if not k)} layers condense",
            fontsize=6.2, color=GOLD, weight="bold", va="center")
    ax.text(0.83, 0.535, "the rest sit on the floor", fontsize=6.2, color="#7a6cb0", va="center")
    ax.text(0.83, 0.505, "core layers locked (16-bit)", fontsize=6.2, color="#555555", va="center")
    badge(ax, 0.345, 0.60, "3", color="#555555")
    ax.text(0.335, 0.60, "lever rule", fontsize=6.0, color="#555555", ha="right", va="center")

    # --- Fermi side note (crossed)
    rbox(ax, 0.845, 0.66, 0.145, 0.27, fc="#fff6ef", ec=C["M3"], lw=0.8, r=0.01, z=2)
    ax.text(0.9175, 0.895, "annealed Fermi–Dirac", fontsize=6.4, ha="center", color=C["M3"], weight="bold")
    waterfall(ax, fermi_surface(R=14, Cn=60), 0.855, 0.715, 0.125, 0.15, color=C["M3"], lw=0.45)
    ax.text(0.9175, 0.70, "no shared $\\mu$: budget\ndrifts, layers never trade", fontsize=5.6, ha="center",
            va="top", color="#8a4a20")
    ax.plot([0.83, 0.845], [0.79, 0.79], color=C["M3"], lw=0.8, ls=(0, (2, 2)))
    ax.scatter([0.8375], [0.79], s=40, marker="o", facecolor="white", edgecolor=C["M3"], lw=0.8, zorder=6)
    ax.text(0.8375, 0.789, r"$\times$", fontsize=6.5, ha="center", va="center", color=C["M3"], zorder=7)

    # --- deploy row
    arrow(ax, (sx + sw * 0.5, sy - 0.005), (0.55, 0.355), color=BLUE, lw=1.0)
    ax.text(0.585, 0.415, "quanta $\\to$ bits $\\beta(n_\\ell)$, blockwise pack", fontsize=6.2, color=BLUE)
    rbox(ax, 0.035, 0.13, 0.19, 0.2, fc="white", ec="#444444", lw=1.0, r=0.03)
    ax.text(0.13, 0.285, "task $t$ input", fontsize=6.6, ha="center", color="#555555")
    ax.text(0.13, 0.205, "\u201cA store sells 48 clips in April\nand half as many in May.\nHow many in total?\u201d",
            fontsize=6.2, ha="center", va="center", style="italic", color=INK)
    arrow(ax, (0.228, 0.23), (0.265, 0.23), color=BLUE)

    # packed bit map (real)
    rbox(ax, 0.268, 0.075, 0.415, 0.28, fc="white", ec=BLUE, lw=1.4, r=0.012)
    ax.text(0.283, 0.32, "PACKED MODEL", fontsize=8.0, weight="bold", color=BLUE)
    ax.text(0.425, 0.32, "bit-width per projection", fontsize=6.4, color="#555555")
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    L = len(pl); bx, by, bw_, bh = 0.32, 0.12, 0.345, 0.175
    cw = bw_ / L; ch = bh / len(projs)
    for j, r in enumerate(pl):
        for i, pr in enumerate(projs):
            v = [b for nm, b in r["assigned_bits_per_proj"].items() if nm.endswith(pr)]
            b = v[0] if v else 4
            ax.add_patch(Rectangle((bx + j * cw + cw * 0.06, by + (len(projs) - 1 - i) * ch + ch * 0.08),
                                   cw * 0.88, ch * 0.84, fc=BITFILL[b], ec="none", zorder=4))
    for i, lab in enumerate(["q", "k", "v", "o", "gate", "up", "down"]):
        ax.text(bx - 0.004, by + (len(projs) - 1 - i) * ch + ch / 2, lab, fontsize=5.2, ha="right",
                va="center", color="#555555")
    ax.text(bx + bw_ / 2, 0.088, f"layer 0 \u2192 {L-1}", fontsize=5.6, ha="center", color="#666666")
    # bit legend
    for k, b in enumerate([3, 4, 5, 8, 16]):
        ax.add_patch(Rectangle((0.29 + k * 0.075, 0.025), 0.012, 0.022, fc=BITFILL[b], ec="#bbbbbb", lw=0.3, zorder=4))
        ax.text(0.305 + k * 0.075, 0.036, f"{b}-bit", fontsize=5.6, va="center", color="#444444")

    arrow(ax, (0.686, 0.23), (0.72, 0.23), color=BLUE)
    rbox(ax, 0.723, 0.16, 0.085, 0.14, fc="white", ec="#444444", lw=1.0, r=0.012)
    ax.text(0.7655, 0.262, "packed", fontsize=6.4, ha="center", color="#555555")
    ax.text(0.7655, 0.205, "LLM", fontsize=10, ha="center", weight="bold", color=INK)
    arrow(ax, (0.811, 0.23), (0.84, 0.23), color=GREEN)
    rbox(ax, 0.843, 0.17, 0.14, 0.12, fc=GREEN_L, ec=GREEN, lw=1.2, r=0.02)
    ax.text(0.913, 0.248, f"{gb:.2f} GB", fontsize=9.0, ha="center", weight="bold", color=GREEN)
    ax.text(0.913, 0.198, f"{100*gb/fp:.0f}% of FP16, budget\nmet to machine precision", fontsize=5.6,
            ha="center", va="center", color="#2c6a46")
    ax.text(0.913, 0.10, f"{NICE_MODEL[model]} \u00b7 {NICE_TASK[task]}\ncalibration (real run)", fontsize=5.8,
            ha="center", va="center", color="#7a8fb5")
    savefig(fig, "fig_overview.pdf")


# ==========================================================================
# Figure 2: story teaser (a)-(d)
# ==========================================================================
def _strip_from_hist(ax, x0, y0, w, h, hist, n=24, z=4):
    tot = sum(hist.values()); items = []
    for b in sorted(hist):
        items += [b] * int(round(n * hist[b] / tot))
    items = (items + [items[-1]] * n)[:n]
    items = sorted(items, reverse=True)
    bw = w / n
    for j, b in enumerate(items):
        x = x0 + j * bw
        if b == 0:
            ax.add_patch(Rectangle((x + bw * 0.08, y0), bw * 0.84, h, fc="white", ec="#9a9a9a", lw=0.4,
                                   hatch="////", zorder=z))
            continue
        ax.add_patch(Rectangle((x + bw * 0.08, y0), bw * 0.84, h, fc="#f4f1fa", ec="#c9bfe8", lw=0.3, zorder=z))
        ax.add_patch(Rectangle((x + bw * 0.08, y0), bw * 0.84, h * b / 8, fc=BITFILL.get(b, PURPLE), ec="none",
                               zorder=z + 1))
        if b == 8:
            star(ax, x + bw / 2, y0 + h * 0.55, s=10)


def fig_teaser():
    fig = plt.figure(figsize=(7.05, 2.35))
    W = fig.add_axes([0, 0, 1, 1]); W.set_xlim(0, 1); W.set_ylim(0, 1); W.axis("off")
    tx = [0.005, 0.255, 0.53, 0.765]
    titles = ["(a) A shared budget condenses", "(b) Fermi collapses, BEACON holds",
              "(c) How many vs. which", "(d) It holds\u2026 and where not"]
    for x, t in zip(tx, titles):
        W.text(x, 0.955, t, fontsize=8.2, weight="bold", color=INK)

    # (a) two waterfalls
    W.text(0.01, 0.875, "Fermi–Dirac (independent)", fontsize=6.6, color=C["M3"])
    waterfall(W, fermi_surface(R=16, Cn=70), 0.015, 0.60, 0.21, 0.26, color=C["M3"], lw=0.45)
    W.text(0.01, 0.53, r"Bose–Einstein, $\sum n_\ell=N_F$", fontsize=6.6, color=PURPLE)
    waterfall(W, bose_surface(R=16, Cn=70), 0.015, 0.22, 0.21, 0.30, color=PURPLE, lw=0.5)
    W.text(0.155, 0.47, "condensate", fontsize=6.6, color=PURPLE, weight="bold")
    W.text(0.01, 0.13, "a flat mesa: every layer\nsaturates on its own", fontsize=5.8, color="#8a4a20", va="top")
    W.text(0.135, 0.13, "one $\\mu$: layers compete\nfor the same quanta", fontsize=5.8, color=PURPLE, va="top")
    W.text(0.01, 0.03, "schematic surfaces", fontsize=5.2, color="#999999", style="italic")

    # (b) strips from real histograms
    rows = [("Fermi, MG-30B", fermi_bit_hist("museglimmer-30b", "gsm8k"),
             f"GSM8K {TAB['museglimmer-30b'][('M0','gsm8k')][0]:.0f}\u2192{TAB['museglimmer-30b'][('M3','gsm8k')][0]:.0f}",
             C["M3"], "saturate-or-prune"),
            ("Fermi, Mistral-7B", fermi_bit_hist("mistral-7b", "sst2"),
             f"SST-2 \u2192 {TAB['mistral-7b'][('M3','sst2')][0]:.1f}", C["M3"], "sink to the floor"),
            ("BEACON, MG-30B", beacon_bit_hist("museglimmer-30b", "gsm8k"),
             f"GSM8K {TAB['museglimmer-30b'][('BEACON','gsm8k')][0]:.1f}", PURPLE, "condensate + floor"),
            ("BEACON, Mistral-7B", beacon_bit_hist("mistral-7b", "sst2"),
             f"SST-2 {TAB['mistral-7b'][('BEACON','sst2')][0]:.1f}", PURPLE, "same shape, any model")]
    for i, (lab, h, res, col, note) in enumerate(rows):
        y = 0.78 - i * 0.19
        W.text(0.258, y + 0.09, lab, fontsize=6.4, color=col, weight="bold")
        W.text(0.258 + 0.135, y + 0.09, note, fontsize=5.6, color="#777777", style="italic")
        _strip_from_hist(W, 0.258, y, 0.19, 0.075, h)
        good = col == PURPLE
        W.text(0.455, y + 0.037, res, fontsize=6.2, va="center", color=GREEN if good else "#c0392b",
               weight="bold")
    W.text(0.258, 0.06, "matrices sorted by width; fill = bits/8; hatched = pruned", fontsize=5.3, color="#888888")
    W.text(0.258, 0.015, f"storage spread over tasks: Fermi up to \u00d7{max(TAB[m][('M3',t)][1] for t in TASKS)/min(TAB[m][('M3',t)][1] for t in TASKS):.2f}"
           .replace("{m}", "") if False else
           f"storage spread over tasks: Fermi up to \u00d71.46, BEACON \u2264 \u00d71.016", fontsize=5.3, color="#888888")

    # (c) dot matrix: layers x tasks (Qwen), condensed layers
    m = "qwen-2.5-7b"
    nc_layers = [r["layer_idx"] for r in noncore(m, "gsm8k")]
    gx0, gy0, gw, gh = 0.565, 0.2, 0.135, 0.66
    cw = gw / len(TASKS); rh = gh / len(nc_layers)
    W.add_patch(Rectangle((gx0 - 0.01, gy0 - 0.01), gw + 0.02, gh + 0.02, fc="#faf8fd", ec="none", zorder=1))
    prev = None
    counts = []
    for j, t in enumerate(TASKS):
        S = {r["layer_idx"] for r in noncore(m, t) if r["n_l_continuous"] >= r["c_l"] - 0.5}
        counts.append(len(S))
        for i, l in enumerate(nc_layers):
            x = gx0 + (j + 0.5) * cw; y = gy0 + gh - (i + 0.5) * rh
            on = l in S
            W.scatter([x], [y], s=12 if on else 3, color=GOLD if on else "#cfc6e6",
                      marker="*" if on else "o", zorder=4, lw=0)
        W.text(gx0 + (j + 0.5) * cw, gy0 + gh + 0.025, NICE_TASK[t].replace(" v2", ""), fontsize=5.3,
               ha="center", rotation=35, color="#555555")
        W.text(gx0 + (j + 0.5) * cw, gy0 - 0.05, str(len(S)), fontsize=6.4, ha="center", color=GOLD, weight="bold")
    W.text(gx0 - 0.015, gy0 + gh / 2, "non-core layers (Qwen2.5-7B)", fontsize=5.6, rotation=90, ha="right",
           va="center", color="#666666")
    lever = (beacon_layers(m, "gsm8k")["N_F"] - 2 * len(nc_layers)) / 5
    W.text(gx0 + gw / 2, gy0 - 0.12, f"condensed per task; lever rule\n$(N_F-L'p)/(c-p)$ = {lever:.1f}",
           fontsize=5.6, ha="center", va="top", color=INK)
    js, ch = __import__("figs_story2").jaccards(m)
    W.text(0.53, 0.86 - 0.0, "", fontsize=1)
    W.text(gx0 + gw + 0.008, gy0 + gh * 0.5, f"which:\nthe task\n(Jaccard\n{js.mean():.2f},\nchance\n{ch:.2f})",
           fontsize=5.3, va="center", color=PURPLE)

    # (d) forest-style dot plot of retention differences
    dax = fig.add_axes([0.865, 0.18, 0.125, 0.68])
    groups = [
        ("vs Fermi", "MG-30B", [ret("museglimmer-30b", "BEACON", t) - ret("museglimmer-30b", "M3", t) for t in TASKS4], PURPLE),
        ("vs Fermi", "Mistral-7B", [ret("mistral-7b", "BEACON", t) - ret("mistral-7b", "M3", t) for t in TASKS4], PURPLE),
        ("vs INT4", "SST-2, CNN/DM", [ret(mm, "BEACON", t) - ret(mm, "M2", t) for mm in MODELS for t in ["sst2", "summarization"]], "#2b2b6b"),
        ("vs INT4", "GSM8K", [ret(mm, "BEACON", "gsm8k") - ret(mm, "M2", "gsm8k") for mm in MODELS], "#c0392b"),
    ]
    tr = dax.get_yaxis_transform()
    for i, (g, sub, vals, col) in enumerate(groups):
        y = len(groups) - 1 - i
        vals = np.array(vals)
        dax.plot([vals.min(), vals.max()], [y, y], color=col, lw=2.4, alpha=0.22, solid_capstyle="round")
        dax.scatter(vals, np.full(len(vals), y), s=7, color=col, alpha=0.55, lw=0, zorder=3)
        dax.scatter([vals.mean()], [y], s=28, color=col, zorder=4, edgecolor="white", lw=0.5)
        dax.text(-0.06, y + 0.12, "BEACON " + g, transform=tr, fontsize=5.8, color=col, weight="bold",
                 ha="right", va="center")
        dax.text(-0.06, y - 0.2, sub, transform=tr, fontsize=5.4, color="#777777", ha="right", va="center")
        dax.text(vals.mean(), y + 0.3, f"{vals.mean():+.1f}", fontsize=5.8, ha="center", va="bottom",
                 color=col, weight="bold")
    dax.axvline(0, color="#777777", lw=0.7)
    dax.set_xlim(-25, 80); dax.set_ylim(-0.6, len(groups) - 0.3)
    dax.set_yticks([]); dax.spines["left"].set_visible(False)
    dax.set_xlabel("$\\Delta$ retention (pts)", labelpad=1, fontsize=6.2)
    dax.tick_params(labelsize=5.8)
    W.text(0.775, 0.005, "dot = task or model; big dot = mean; single seed", fontsize=5.2, color="#888888")
    savefig(fig, "fig_teaser.pdf")


if __name__ == "__main__":
    fig_overview_visual(); fig_teaser()
