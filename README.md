# TRACE-UAV RQ1: Explainable Multi-Source Evidence Fusion for Launch-Region Attribution

Paper (IEEE Transactions on Information Forensics and Security format), Tier-1 Monte Carlo benchmark and Tier-2 replay of 199 real PX4 flights for the launch-region module of TRACE-UAV.

## Contents

| Path | What it holds |
| --- | --- |
| `paper/trace_uav_rq1_ieee.tex` | Main manuscript (IEEEtran journal, two-column) |
| `paper/results_section.tex`, `paper/results_macros.tex` | Section VIII and result sentences, inputs to the main file |
| `paper/references.bib` | Bibliography |
| `paper/figures/` | Figs. 2-6, from `sim/make_figures.py`, `sim/make_real_figure.py` and `sim/make_sensitivity_fig.py` |
| `paper/trace_uav_rq1_ieee.pdf` | Compiled manuscript |
| `submission-tifs/` | PDF, LaTeX source zip and cover letter for IEEE TIFS |
| `submission-taes-desk-rejected/` | Earlier TAES version (desk-rejected), kept for record |
| `sim/` | Simulation, case study, figure and table scripts |
| `results/results.json` | Per-trial outputs of the 1100-incident run used in the paper |
| `results/case.json`, `results/case_maps.npz` | Fig. 3 case study (seed 5000) |
| `results/summary.json` | Aggregate metrics behind Table III and the text |
| `results/conformal.json` | Split-conformal baseline (Table III row) |
| `results/sensitivity.json`, `results/sensitivity_summary.json` | Sensitivity study, 1900 incidents (Fig. 6) |
| `results/revision/px4_candidates.json` | The 400 public PX4 Flight Review logs drawn (ids and public metadata) |
| `results/revision/real_detour.json` | Per-flight Tier-2 results, detour route model (Table IV, Fig. 5) |
| `results/revision/real_direct.json`, `real_detour_tf.json` | Route-model ablations |
| `results/revision/calib.json`, `results_with_scores.json`, `conformal_sim.json` | Conformal calibration set, rerun with scores, simulated conformal results |
| `results/revision/real_summary.json` | Aggregates behind Table IV and the Tier-2 text |
| `results/revision/example_flight.npz` | Fig. 5(c) flight, coordinates relative to the end point |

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

Tier 2 (real flights; also needs pyulog and network access to cdn.logs.px4.io):

    python3 sim/fetch_px4_logs.py results/revision/px4_candidates.json NPZ     # downloads 400 logs
    PYTHONPATH=sim python3 sim/real_replay.py NPZ real_detour.json             # about 1 h on 4 cores
    TRACE_DETOUR=0 PYTHONPATH=sim python3 sim/real_replay.py NPZ real_direct.json
    TRACE_RADAR_TF=1 PYTHONPATH=sim python3 sim/real_replay.py NPZ real_detour_tf.json
    python3 sim/trace_sim.py CAL --calib 400                                  # conformal calibration set
    python3 sim/make_real_summary.py results/revision results/revision/real_summary.json
    python3 sim/make_real_figure.py results/revision/real_detour.json results/revision/example_flight.npz paper/figures/fig_real.pdf

## Scope of the results

Tier 1 (simulation) and Tier 2 (replay of 199 real PX4 flights, with evidence derived from the
real tracks and simulated sensor noise) are reported. Controlled sorties with measured sensor
errors and Tier 3 (examiner study) are planned and are described as such in the paper.
