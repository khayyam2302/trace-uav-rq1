"""LaTeX rows for Table III. Usage: python3 make_table.py results.json"""
import json
import sys
import numpy as np
from decimal import Decimal, ROUND_HALF_UP


def r2(x):
    """Round half up to two decimals, so 0.855 prints as 0.86."""
    return str(Decimal(repr(round(float(x), 6))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))

d = json.load(open(sys.argv[1]))["trials"]
conds = [("random", 0.0), ("random", 0.25), ("random", 0.4), ("deception", 1), ("deception", 2)]
names = [("trace", "TRACE (EM, SL priors)"), ("flat", "EM, flat priors"), ("fixed", "Robust, fixed $r_k$"),
         ("naive", "Naive product"), ("murphy", "Murphy average"), ("single", "Oracle single source")]


def cllr(lt, lf):
    lt = np.clip(np.array(lt), 1e-300, 1e300)
    lf = np.clip(np.array(lf), 1e-300, 1e300)
    return 0.5 * (np.mean(np.log2(1 + 1 / lt)) + np.mean(np.log2(1 + lf)))


for key, lab in names:
    cells = []
    for e, l in conds:
        S = [t[key] for t in d if t["exp"] == e and t["level"] == l]
        cov = np.mean([s["cov90"] for s in S])
        area = np.median([s["area90"] for s in S])
        c = cllr([s["lr_true"] for s in S], [s["lr_false"] for s in S])
        cells.append(f"{r2(cov)} & {area:.0f} & {r2(c)}")
    print(lab + " & " + " & ".join(cells) + r" \\")
