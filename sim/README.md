# TRACE-UAV RQ1 Tier-1 simulation

Reproduces Table III and Figs. 2-5 of the paper.

    python3 trace_sim.py OUTDIR            # 1100 trials, ~28 min on 4 cores
    python3 case_study.py OUTDIR_CASE      # Fig. 3 case (seed 5000), ~40 s
    python3 make_figures.py OUTDIR OUTDIR_CASE FIGDIR
    python3 make_table.py OUTDIR/results.json

Settings: 320 x 320 km domain, 4 km cells (6400), 12 x 12 stratified waypoint grid
(TRACE_MWP=144), cell-integrated GNSS likelihood, EM <= 15 iterations,
200 trials per random-corruption level, 100 per deception level.
results.json, case.json and case_maps.npz in this folder are the outputs used in the paper.
Requires numpy, scipy, matplotlib.
