# BEACON — ACL long-paper submission

**BEACON: Bose–Einstein Allocation of Capacity Over Network Layers**

[BEACON-SW team docs](docs/README.md) · [Mistral-7B experiment](docs/rishabh/README.md)

Compiled paper: `BEACON_acl.pdf` (8 pages of main text plus Limitations and Ethics, then references and appendices A–F).

## Build
    pdflatex BEACON_acl && bibtex BEACON_acl && pdflatex BEACON_acl && pdflatex BEACON_acl
On Overleaf, upload the folder and set `BEACON_acl.tex` as the main document.
`\usepackage[review]{acl}` anonymises the paper and adds line numbers; switch it to `[final]` for camera-ready.

## Regenerate every number, table and figure
    cd scripts && python3 make_all.py      # needs numpy, scipy, matplotlib
No number in the text is typed by hand. Prose numbers are macros in `numbers.tex`, tables are in `tables/`, and figures are in `figures/`. All of them are written by the script from `data/` (raw benchmark JSONs) and `logs/full_run.log` (wall-clock times).

## Layout
| Path | Content |
|---|---|
| `BEACON_acl.tex` | main paper |
| `appendix.tex` | proofs (incl. the lever-rule proposition), accounting, evidence correlations, annealing logs, per-task allocations, reproducibility |
| `custom.bib` | bibliography |
| `acl.sty`, `acl_natbib.bst` | official ACL style files (github.com/acl-org/acl-style-files) |
| `scripts/common.py` | data loader, styling, exact shared-μ solver, log parser |
| `scripts/figs_visual.py` | illustrated overview and teaser figures |
| `scripts/figs_story.py`, `figs_story2.py` | remaining figure code |
| `scripts/make_all.py` | master script (figures, tables, `numbers.tex`) |
| `data/` | raw per-run results and audits: Muse-Glimmer-30B and Llama-3.1-8B (round 1), Qwen2.5-7B and Mistral-7B (round 2) |
| `logs/full_run.log` | round-2 run log (used for allocation wall-clock times) |

## Figure map
1. `fig_overview`: illustrated pipeline (calibration time → Bose occupation → allocation strip → packed model). Strip, evidence map, bit map and storage come from the real Qwen2.5-7B / GSM8K run; the 3-D occupation surfaces are schematic.
1b. `fig_teaser`: the story in four panels (laws, measured collapse vs. condensate strips, how-many-vs-which dot matrix, retention-difference plot).
2. `fig_laws`: Fermi–Dirac vs Bose–Einstein occupancy; competitive redistribution.
3. `fig_fermi`: the two Fermi failure modes, budget drift across tasks, and the annealing staircase.
4. `fig_regime`: quality vs storage for all 4 models.
5. `fig_condensate`: data collapse of 20 runs, the lever rule, and task-dependence of the condensate.
6. `fig_weaklink`: BEACON−INT4 per task; GSM8K retention vs the share of sub-4-bit matrices.
7. `fig_design`: allocation-only counterfactuals (temperature, floor, ceiling). **No model was evaluated for these.**

Appendix figures: `fig_app_evidence`, `fig_app_anneal`, `fig_app_taskheat`, `fig_app_pareto`.

## Provenance and honesty notes
* The reference solver reproduces every logged μ* and occupancy to about 1e-15. Figure 7 only re-solves logged energies and contains no quality claims.
* All runs are single-seed. The paper states plainly that uniform INT4 beats BEACON at the evaluated operating point on the 7–8B models.
* The uploaded `Readme.md` described an unrelated paper (ACP, model collapse) and was not used.
* Two experiments the paper points to as next steps: (i) floor p = 3 quanta (4 bits), optionally with ceiling c = 5; (ii) the low-budget regime ρ < 0.4.
