"""Shared data access, styling and solver for the BEACON (ACL) figures.

Every number used in the paper is computed from the raw benchmark JSONs in
../data/ (and the run log in ../logs/ for wall-clock costs).  Nothing is typed
by hand.
"""
import json, os, re, collections, datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")
TABS = os.path.join(ROOT, "tables")
LOGS = os.path.join(ROOT, "logs")
for d in (FIGS, TABS):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------- style
for f in ["/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bolditalic.otf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.3, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "figure.dpi": 220, "pdf.fonttype": 42,
})

C = {"M0": "#3d3d3d", "M1": "#9cb8d1", "M2": "#3f6fa6", "M3": "#e07b39",
     "BEACON": "#a3195b", "BEACON_SW": "#0d9488", "grey": "#9a9a9a", "accent": "#138a7a",
     "light": "#f4eef2", "gold": "#e0a800"}
COND_LABEL = {"M0": "FP16", "M1": "INT8", "M2": "INT4", "M3": "Fermi--Dirac", "BEACON": "BEACON", "BEACON_SW": r"\textbf{BEACON-SW}"}
COND_LABEL_MPL = {"M0": "FP16", "M1": "INT8", "M2": "INT4", "M3": "Fermi–Dirac", "BEACON": "BEACON", "BEACON_SW": "BEACON–SW"}
CONDS = ["M0", "M1", "M2", "M3", "BEACON", "BEACON_SW"]

MODELS = ["museglimmer-30b", "llama-3_1-8b", "qwen-2.5-7b", "mistral-7b"]
NICE_MODEL = {"museglimmer-30b": "Muse-Glimmer-30B", "llama-3_1-8b": "Llama-3.1-8B",
              "qwen-2.5-7b": "Qwen2.5-7B", "mistral-7b": "Mistral-7B"}
SHORT_MODEL = {"museglimmer-30b": "MG-30B", "llama-3_1-8b": "Llama-8B",
               "qwen-2.5-7b": "Qwen-7B", "mistral-7b": "Mistral-7B"}
TAG = {"museglimmer-30b": "MG", "llama-3_1-8b": "LL", "qwen-2.5-7b": "QW", "mistral-7b": "MI"}
MCOL = {"museglimmer-30b": "#6b3fa0", "llama-3_1-8b": "#138a7a",
        "qwen-2.5-7b": "#e0a800", "mistral-7b": "#d0453a"}
MMARK = {"museglimmer-30b": "D", "llama-3_1-8b": "o", "qwen-2.5-7b": "s", "mistral-7b": "^"}

TASKS = ["sst2", "squad_v2", "gsm8k", "summarization", "icd10"]
NICE_TASK = {"sst2": "SST-2", "squad_v2": "SQuAD v2", "gsm8k": "GSM8K",
             "summarization": "CNN/DM", "icd10": "ICD-10"}
PRIMARY = {"sst2": "sst2_acc", "squad_v2": "squad_f1", "gsm8k": "gsm8k_strict_acc",
           "summarization": "rougeL", "icd10": "icd10_micro_f1"}
QUANTA_TO_BITS = {0: 2, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 8, 7: 8}


def _norm_tasks(d):
    """Old runs call the probe 'icd10', new runs 'icd10_synthetic_probe'."""
    out = {}
    for k, v in d.items():
        kk = "icd10" if k.startswith("icd10") else k
        if isinstance(v, dict):
            v = {a.replace("icd10_synthetic_probe", "icd10"): b for a, b in v.items()}
        out[kk] = v
    return out


_cache = {}


def load(model, cond, audit=False):
    key = (model, cond, audit)
    if key in _cache:
        return _cache[key]
    p = os.path.join(DATA, f"{model}__{cond}{'__audit' if audit else ''}.json")
    if not os.path.exists(p):
        _cache[key] = None
        return None
    with open(p) as fh:
        d = json.load(fh)
    for sec in ("tasks", "m3", "bosesir"):
        if sec in d and isinstance(d[sec], dict):
            d[sec] = _norm_tasks(d[sec])
    _cache[key] = d
    return d


def _metric(td, t):
    td = {k.replace("icd10_synthetic_probe", "icd10"): v for k, v in td.items()}
    return td.get(PRIMARY[t], np.nan)


def arm_table(model):
    """(cond, task) -> (metric, GB, bits/weight, FP16-equivalent GB)."""
    out = {}
    for cond in ["M0", "M1", "M2"]:
        d = load(model, cond)
        for t in TASKS:
            out[(cond, t)] = (_metric(d["tasks"][t], t), d["weights_gb"],
                              d["compression"]["effective_avg_bits_per_weight"],
                              d["weights_fp16_equivalent_gb"])
    for cond, src, key in [("M3", "M3", "m3"), ("BEACON", "BOSESIR", "bosesir"), ("BEACON_SW", "BEACON_SW", "beacon_sw")]:
        d = load(model, src)
        if d is not None:
            k = key if key in d else ("bosesir" if "bosesir" in d else None)
            if k:
                for t in TASKS:
                    if t in d[k]:
                        b = d[k][t]
                        out[(cond, t)] = (_metric(b["task_metrics"], t), b["weights_gb"],
                                          b["compression"]["effective_avg_bits_per_weight"],
                                          b["weights_fp16_equivalent_gb"])
                    else:
                        out[(cond, t)] = (np.nan, np.nan, np.nan, np.nan)
        else:
            for t in TASKS:
                out[(cond, t)] = (np.nan, np.nan, np.nan, np.nan)
    return out


TAB = {m: arm_table(m) for m in MODELS}


def ret(model, cond, t):
    return 100.0 * TAB[model][(cond, t)][0] / TAB[model][("M0", t)][0]


def ret_mean(model, cond, tasks=TASKS):
    return float(np.mean([ret(model, cond, t) for t in tasks]))


TASKS4 = [t for t in TASKS if t != "icd10"]


def gb_mean(model, cond):
    vals = [TAB[model][(cond, t)][1] for t in TASKS if np.isfinite(TAB[model][(cond, t)][1])]
    return float(np.mean(vals)) if vals else float("nan")


def storage_pct(model, cond):
    return 100.0 * gb_mean(model, cond) / TAB[model][("M0", "sst2")][3]


# ---------------------------------------------------------------- allocations
def beacon_layers(model, task):
    a = load(model, "BOSESIR", audit=True)["bosesir"][task]
    return a


def noncore(model, task):
    a = beacon_layers(model, task)
    return [r for r in a["per_layer"] if not r["is_core_layer"]]


def beacon_bit_hist(model, task=None, noncore_only=True):
    agg = collections.Counter()
    for t in ([task] if task else TASKS):
        for r in beacon_layers(model, t)["per_layer"]:
            if noncore_only and r["is_core_layer"]:
                continue
            for _, b in r["assigned_bits_per_proj"].items():
                agg[int(b)] += 1
    return agg


def fermi_bit_hist(model, task=None):
    agg = collections.Counter()
    d = load(model, "M3")["m3"]
    for t in ([task] if task else TASKS):
        for b, n in d[t]["bit_assignment_summary"]["thermal_bit_histogram"].items():
            agg[int(b)] += n
    return agg


def frac_below4(hist):
    tot = sum(hist.values())
    return sum(v for k, v in hist.items() if k < 4) / tot


# ---------------------------------------------------------------- solver
def bose_solve(E, c, p, NF, TB=1.0, eps=1e-8):
    """Saturation-aware shared-mu solver (Algorithm 1), heterogeneous c, p."""
    E = np.asarray(E, float); c = np.broadcast_to(np.asarray(c, float), E.shape).copy()
    p = np.broadcast_to(np.asarray(p, float), E.shape).copy()
    n = np.full(E.shape, np.nan)
    free = np.ones(E.shape, bool)
    mu_out = np.nan
    for _ in range(len(E) + 2):
        if not free.any():
            break
        res = NF - np.nansum(np.where(free, 0.0, n))
        Ef, cf, pf = E[free], c[free], p[free]
        if res <= pf.sum():
            n[free] = pf; break
        if res >= cf.sum():
            n[free] = cf; break
        emin = Ef.min()

        def occ(gap):
            x = np.clip((Ef - (emin - gap)) / TB, 1e-300, 700)
            return np.clip(1.0 / (np.expm1(x) + eps), pf, cf)

        lo, hi = 1e-12, 60.0 * max(TB, 1.0)
        if occ(lo).sum() < res:
            sat = occ(lo) >= cf - 1e-9
            if not sat.any():
                n[free] = cf; break
            idx = np.where(free)[0][sat]
            n[idx] = c[idx]; free[idx] = False
            continue
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if occ(mid).sum() - res > 0:
                lo = mid
            else:
                hi = mid
        g = np.sqrt(lo * hi)
        n[free] = occ(g); mu_out = emin - g; free[:] = False
    return n, mu_out


def window_width(c, p, TB=1.0):
    """Width (in energy units) of the band of E-mu in which p < n < c."""
    return TB * np.log((1 + 1.0 / p) / (1 + 1.0 / c))


# ---------------------------------------------------------------- log parsing
def _ts(line):
    return datetime.datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")


def allocation_times():
    """Wall-clock allocation-decision time per (model, method, task) from the log.
    Fermi: task start -> 'Cooling stopped'.  BEACON: task start -> last evidence step."""
    p = os.path.join(LOGS, "full_run.log")
    out = collections.defaultdict(dict)
    if not os.path.exists(p):
        return out
    model = None; start = None; task = None; method = None; last_ev = None
    with open(p, errors="ignore") as fh:
        for ln in fh:
            if not re.match(r"\d{4}-\d\d-\d\d ", ln):
                continue
            m = re.search(r"Starting arm: model=(\S+) condition=(\S+)", ln)
            if m:
                model = m.group(1); continue
            m = re.search(r"M3 \(task-specific BoseComp\): starting task=(\S+)", ln)
            if m:
                task = m.group(1).replace("icd10_synthetic_probe", "icd10"); start = _ts(ln); method = "M3"; continue
            if "Cooling stopped" in ln and method == "M3" and start:
                out[(model, "M3")][task] = (_ts(ln) - start).total_seconds(); start = None; continue
            m = re.search(r"BOSE-Condense allocation for task=(\S+)", ln)
            if m:
                task = m.group(1).replace("icd10_synthetic_probe", "icd10"); start = _ts(ln); method = "BEACON"; continue
            m = re.search(r"BOSESIR evidence step (\d+)/(\d+)", ln)
            if m and method == "BEACON" and start and m.group(1) == m.group(2):
                out[(model, "BEACON")][task] = (_ts(ln) - start).total_seconds(); start = None
    return out


def savefig(fig, name):
    fig.savefig(os.path.join(FIGS, name))
    plt.close(fig)
