# TRACE-UAV RQ1: Explainable Multi-Source Evidence Fusion for Launch-Region Attribution

Paper (IEEE TAES format) and Tier-1 Monte Carlo benchmark for the launch-region module of TRACE-UAV.

## Contents

| Path | What it holds |
| --- | --- |
| `paper/trace_uav_rq1_ieee.tex` | Main manuscript (IEEEtran journal, two-column) |
| `paper/results_section.tex`, `paper/results_macros.tex` | Section VIII and result sentences, inputs to the main file |
| `paper/references.bib` | Bibliography |
| `paper/figures/` | Figs. 2-5 (PDF and PNG), from `sim/make_figures.py` and `sim/make_sensitivity_fig.py` |
| `paper/trace_uav_rq1_ieee.pdf` | Compiled manuscript |
| `submission/` | Final PDF, LaTeX source zip and cover letter for TAES |
| `sim/` | Simulation, case study, figure and table scripts |
| `results/results.json` | Per-trial outputs of the 1100-incident run used in the paper |
| `results/case.json`, `results/case_maps.npz` | Fig. 3 case study (seed 5000) |
| `results/summary.json` | Aggregate metrics behind Table III and the text |
| `results/conformal.json` | Split-conformal baseline (Table III row) |
| `results/sensitivity.json`, `results/sensitivity_summary.json` | Sensitivity study, 1900 incidents (Fig. 5) |

## Build the paper

    cd paper && latexmk -pdf trace_uav_rq1_ieee.tex

## Reproduce the results

Requires Python 3 with numpy, scipy, matplotlib and scikit-learn.

    python3 sim/trace_sim.py OUT            # 1100 trials, about 28 min on 4 cores
    python3 sim/case_study.py OUT_CASE      # Fig. 3 case, about 40 s
    python3 sim/make_figures.py OUT OUT_CASE paper/figures
    python3 sim/make_table.py OUT/results.json
    python3 sim/conformal_baseline.py OUT/results.json results/conformal.json
    python3 sim/sensitivity.py results/sensitivity.json                       # about 16 min
    python3 sim/make_sensitivity_fig.py results/sensitivity.json paper/figures

## Scope of the results

Only Tier 1 (simulation) has been run. Tier 2 (redacted PX4 logs and controlled flights) and
Tier 3 (examiner study) are planned and are described as such in the paper.
