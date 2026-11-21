#!/usr/bin/env python3
"""Regenerate every figure, table and prose number of the BEACON ACL paper.

    cd scripts && python3 make_all.py

Inputs : ../data/*.json (raw benchmark outputs), ../logs/full_run.log (wall-clock)
Outputs: ../figures/*.pdf, ../tables/*.tex, ../numbers.tex
"""
from common import *
import figs_story as A
import figs_story2 as B
import figs_visual as V

NUM = []
DIG = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
       "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def mac(name, val, fmt="{:.1f}"):
    name = "".join(DIG.get(ch, ch) for ch in name)
    name = "".join(ch for ch in name if ch.isalpha())
    NUM.append(r"\newcommand{\%s}{%s}" % (name, fmt.format(val) if not isinstance(val, str) else val))


def f(x, d=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


# ------------------------------------------------------------------ tables
def write_main_table():
    L = [r"\begin{tabular}{@{}l rrr rrrrr rr@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{\textit{storage}} & \multicolumn{5}{c}{\textit{task metric}} & \multicolumn{2}{c}{\textit{retained (\%)}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}\cmidrule(l){10-11}",
         r"Condition & GB & \%FP16 & b/w & SST-2 & SQuAD & GSM8K & CNN/DM & ICD-10 & all 5 & w/o ICD \\",
         r"\midrule"]
    for k, m in enumerate(MODELS):
        if k:
            L.append(r"\midrule")
        L.append(r"\multicolumn{11}{@{}l}{\textbf{%s}} \\" % NICE_MODEL[m])
        for cond in CONDS:
            v_check = TAB[m].get((cond, "gsm8k"))
            if v_check is None or not np.isfinite(v_check[0]):
                continue
            lab = {"M0": "FP16", "M1": "INT8", "M2": "INT4", "M3": "Fermi--Dirac",
                   "BEACON": r"\textbf{BEACON}", "BEACON_SW": r"\textbf{BEACON-SW}"}[cond]
            vals = [TAB[m][(cond, t)][0] for t in TASKS]
            bpw = np.mean([TAB[m][(cond, t)][2] for t in TASKS])
            cells = " & ".join(f(v, 1 if v >= 10 else 2) for v in vals)
            row = (f"{lab} & {f(gb_mean(m, cond))} & {f(storage_pct(m, cond), 0)} & {f(bpw, 2)} & {cells} & "
                   f"{f(ret_mean(m, cond))} & {f(ret_mean(m, cond, TASKS4))} \\\\")
            if "BEACON" in cond:
                row = r"\rowcolor{beaconbg}" + row
            L.append(row)
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TABS, "tab_main.tex"), "w").write("\n".join(L) + "\n")


def alloc_stats(m):
    rows = []
    for t in TASKS:
        a = beacon_layers(m, t); nc = noncore(m, t)
        c = np.array([r["c_l"] for r in nc], float); p = np.array([r["p_l"] for r in nc], float)
        E = np.array([r["energy_E_l"] for r in nc])
        pred = (a["N_F"] - p.sum()) / (np.median(c) - p.mean())
        obs = sum(r["n_l_continuous"] >= r["c_l"] - 0.5 for r in nc)
        inter = sum((r["n_l_continuous"] > r["p_l"] + 1e-6) and (r["n_l_continuous"] < r["c_l"] - 1e-6) for r in nc)
        floor = sum(r["n_l_continuous"] <= r["p_l"] + 1e-6 for r in nc)
        rows.append(dict(pred=pred, obs=obs, inter=inter, floor=floor, sd=E.std(), mu=a["mu"],
                         W=window_width(np.median(c), p.mean(), a["T_B"]), NF=a["N_F"],
                         L=len(a["per_layer"]), core=len(a["core_layers"]), nnc=len(nc),
                         c=int(np.median(c)), p=int(p.mean())))
    return rows


def write_alloc_table():
    L = [r"\begin{tabular}{@{}l rr rr rr r@{}}", r"\toprule",
         r"Model & $(p,c)$ & $N_F$ & $k_{\text{lev}}$ & $k_{\text{obs}}$ & $\frac{W}{\sigma_E}$ & int. & Jacc. \\",
         r"\midrule"]
    for m in MODELS:
        R = alloc_stats(m); js, ch = B.jaccards(m)
        r0 = R[0]
        obs = [r["obs"] for r in R]; inter = [r["inter"] for r in R]
        ws = np.mean([r["W"] / r["sd"] for r in R])
        L.append(f"{SHORT_MODEL[m]} & ({r0['p']},{r0['c']}) & {r0['NF']:.1f} & "
                 f"{r0['pred']:.1f} & {min(obs)}--{max(obs)} & {ws:.2f} & {min(inter)}--{max(inter)} & "
                 f"{js.mean():.2f} ({ch:.2f}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TABS, "tab_alloc.tex"), "w").write("\n".join(L) + "\n")


def write_pertask_alloc_table():
    """Appendix: per (model, task) mu*, condensate size, storage."""
    L = [r"\begin{tabular}{@{}ll rrrr rr@{}}", r"\toprule",
         r"Model & Task & $\mu^\star$ & ceil. & interm. & floor & GB (B) & GB (F) \\", r"\midrule"]
    for k, m in enumerate(MODELS):
        if k:
            L.append(r"\midrule")
        R = alloc_stats(m)
        for t, r in zip(TASKS, R):
            L.append(f"{SHORT_MODEL[m] if t == 'sst2' else ''} & {NICE_TASK[t]} & {r['mu']:.2f} & {r['obs']} & "
                     f"{r['inter']} & {r['floor']} & {TAB[m][('BEACON', t)][1]:.2f} & {TAB[m][('M3', t)][1]:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TABS, "tab_app_alloc.tex"), "w").write("\n".join(L) + "\n")


# ------------------------------------------------------------------ numbers
def write_numbers(wl, comp, corr):
    for m in MODELS:
        tg = TAG[m]
        for cond in CONDS:
            if not any(np.isfinite([TAB[m][(cond, t)][0] for t in TASKS])):
                continue
            mac(f"{tg}{cond}Ret", ret_mean(m, cond)); mac(f"{tg}{cond}RetF", ret_mean(m, cond, TASKS4))
            mac(f"{tg}{cond}GB", gb_mean(m, cond)); mac(f"{tg}{cond}Pct", storage_pct(m, cond), "{:.0f}")
            for t in TASKS:
                v = TAB[m][(cond, t)][0]
                mac(f"{tg}{cond}{t}", v, "{:.2f}" if v < 10 else "{:.1f}")
                mac(f"{tg}{cond}{t}ret", ret(m, cond, t), "{:.0f}")
        g3 = [TAB[m][("M3", t)][1] for t in TASKS]; gb = [TAB[m][("BEACON", t)][1] for t in TASKS]
        mac(f"{tg}driftF", max(g3) / min(g3), "{:.2f}"); mac(f"{tg}driftB", max(gb) / min(gb), "{:.3f}")
        mb = [load(m, "M3")["m3"][t]["bit_assignment_summary"]["mean_thermal_bits"] for t in TASKS]
        mac(f"{tg}fermiBitsMin", min(mb), "{:.2f}"); mac(f"{tg}fermiBitsMax", max(mb), "{:.2f}")
        h = fermi_bit_hist(m); tot = sum(h.values())
        mac(f"{tg}fermiEight", 100 * h.get(8, 0) / tot); mac(f"{tg}fermiZero", 100 * h.get(0, 0) / tot)
        mac(f"{tg}fermiTwo", 100 * h.get(2, 0) / tot)
        mac(f"{tg}fermiPrunedMax", max(load(m, "M3")["m3"][t]["bit_assignment_summary"]["n_pruned_0bit"]
                                       for t in TASKS), "{:.0f}")
        hb = beacon_bit_hist(m); tb = sum(hb.values())
        mac(f"{tg}beaconEight", 100 * hb.get(8, 0) / tb); mac(f"{tg}beaconThree", 100 * hb.get(3, 0) / tb)
        R = alloc_stats(m)
        mac(f"{tg}lever", R[0]["pred"]); mac(f"{tg}obsMin", min(r["obs"] for r in R), "{:.0f}")
        mac(f"{tg}obsMax", max(r["obs"] for r in R), "{:.0f}"); mac(f"{tg}noncore", R[0]["nnc"], "{:.0f}")
        mac(f"{tg}NF", R[0]["NF"]); mac(f"{tg}core", R[0]["core"], "{:.0f}"); mac(f"{tg}layers", R[0]["L"], "{:.0f}")
        mac(f"{tg}sigmaE", np.mean([r["sd"] for r in R]), "{:.2f}")
        mac(f"{tg}floorPct", 100 * np.mean([r["floor"] / r["nnc"] for r in R]), "{:.0f}")
        js, ch = B.jaccards(m)
        mac(f"{tg}jac", js.mean(), "{:.2f}"); mac(f"{tg}jacMin", js.min(), "{:.2f}")
        mac(f"{tg}jacMax", js.max(), "{:.2f}"); mac(f"{tg}jacChance", ch, "{:.2f}")
        mus = [r["mu"] for r in R]; mac(f"{tg}muMin", min(mus), "{:.2f}"); mac(f"{tg}muMax", max(mus), "{:.2f}")
        Cm = corr[m]
        mac(f"{tg}corrUR", Cm[0, 1], "{:.2f}"); mac(f"{tg}corrUI", Cm[0, 2], "{:.2f}")
        mac(f"{tg}corrNmax", np.max(np.abs(Cm[3, :3])), "{:.2f}"); mac(f"{tg}corrDmax", np.max(np.abs(Cm[4, :3])), "{:.2f}")
    mac("windowSeven", window_width(7, 2), "{:.2f}"); mac("windowEleven", window_width(11, 2), "{:.2f}")
    mac("wlRho", wl[0], "{:.2f}"); mac("wlP", wl[1], "{:.3f}"); mac("wlN", wl[2], "{:.0f}")
    names = ["Run", "TSigma", "TEight", "TThirtytwo", "PThree", "PThreeCFive"]
    for nm, (lab, d) in zip(names, comp):
        mac(f"design{nm}Sub", 100 * d.get(3, 0) + 100 * d.get(2, 0), "{:.0f}")
        mac(f"design{nm}Eight", 100 * d.get(8, 0), "{:.0f}")
        mac(f"design{nm}Four", 100 * d.get(4, 0), "{:.0f}")
    T = allocation_times()
    allF = []; allB = []
    for m in MODELS:
        if (m, "M3") in T and T[(m, "M3")]:
            vF = list(T[(m, "M3")].values()); vB = list(T[(m, "BEACON")].values())
            allF += vF; allB += vB
            mac(f"{TAG[m]}timeF", np.mean(vF) / 60, "{:.1f}"); mac(f"{TAG[m]}timeB", np.mean(vB), "{:.1f}")
    if allF:
        mac("timeFmin", min(allF) / 60, "{:.0f}"); mac("timeFmax", max(allF) / 60, "{:.0f}")
        mac("timeBmin", min(allB), "{:.1f}"); mac("timeBmax", max(allB), "{:.1f}")
        mac("timeRatio", np.mean(allF) / np.mean(allB), "{:.0f}")
    else:
        mac("timeFmin", 0, "{:.0f}"); mac("timeFmax", 0, "{:.0f}")
        mac("timeBmin", 0, "{:.1f}"); mac("timeBmax", 0, "{:.1f}")
        mac("timeRatio", 0, "{:.0f}")
    # worst-case (non-ICD) retention
    for cond in ["M3", "BEACON", "M2"]:
        w = min(ret(m, cond, t) for m in MODELS for t in TASKS4)
        mac(f"worst{cond}", w, "{:.0f}")
    open(os.path.join(ROOT, "numbers.tex"), "w").write(
        "% auto-generated by scripts/make_all.py -- do not edit\n" + "\n".join(NUM) + "\n")


def write_time_table():
    T = allocation_times()
    L = [r"\begin{tabular}{@{}l rr r@{}}", r"\toprule",
         r"Model & Fermi (min) & \textsc{Beacon} (s) & ratio \\", r"\midrule"]
    for m in MODELS:
        if (m, "M3") in T and T[(m, "M3")]:
            vF = np.array(list(T[(m, "M3")].values())); vB = np.array(list(T[(m, "BEACON")].values()))
            L.append(f"{SHORT_MODEL[m]} & {vF.mean()/60:.1f} ({vF.min()/60:.1f}--{vF.max()/60:.1f}) & "
                     f"{vB.mean():.1f} ({vB.min():.1f}--{vB.max():.1f}) & {vF.mean()/vB.mean():.0f}$\\times$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TABS, "tab_time.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    V.fig_overview_visual(); V.fig_teaser(); A.fig_laws(); A.fig_fermi(); print("story figs 1-3 ok")
    B.fig_regime(); B.fig_condensate(); wl = B.fig_weaklink(); comp = B.fig_design(); print("figs 4-7 ok")
    corr = B.fig_app_evidence(); B.fig_app_anneal(); B.fig_app_taskheat(); B.fig_app_pareto(); print("appendix ok")
    write_main_table(); write_alloc_table(); write_pertask_alloc_table(); write_time_table()
    write_numbers(wl, comp, corr); print("tables + numbers ok")
