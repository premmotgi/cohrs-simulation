"""
corhs_sweep.py  --  Sensitivity analysis for CoRHS (v2).

Maps the regime where the recompilation<->scheduling coupling helps, and the
honest boundary where it stops helping. Imports the calibrated simulator so the
sweep uses the exact same model and constants.

Three sweeps (AV scenario, 20 seeds each):
  1. Recompilation cost      -> coupling helps iff recompile fits the idle
                                interval between learning windows.
  2. Learning cadence        -> coupling helps iff learning is not so frequent
                                that recompiles cannot amortise.
  3. Deadline budget         -> robustness of the benefit across deadlines.
"""

import json
import statistics

from corhs_sim import Sim, av_scenario, POLICIES


def sweep(param, values, seeds=range(20)):
    rows = []
    for v in values:
        row = {param: v}
        for pol in POLICIES:
            mrs = []
            for s in seeds:
                p = av_scenario()
                p[param] = v
                mrs.append(Sim(p, pol, s).run()["miss_rate"])
            row[pol] = round(statistics.mean(mrs), 2)
        rows.append(row)
    return rows


def print_table(title, param, rows):
    print(f"\n### {title} (miss %, AV, 20 seeds)")
    header = f"{param:>12s} | " + " | ".join(f"{p:>10s}" for p in POLICIES)
    print(header)
    print("-" * len(header))
    for r in rows:
        line = f"{r[param]:>12} | " + " | ".join(f"{r[p]:>10.2f}" for p in POLICIES)
        print(line)


def main():
    out = {}
    out["recompile"] = sweep("recompile", [250, 500, 1000, 1500, 2000])
    print_table("Vs. recompilation cost (ms)", "recompile", out["recompile"])

    out["train_every"] = sweep("train_every", [10, 20, 40, 80])
    print_table("Vs. learning cadence (cycles between updates)",
                "train_every", out["train_every"])

    out["deadline"] = sweep("deadline", [70, 85, 100, 130])
    print_table("Vs. deadline (ms)", "deadline", out["deadline"])

    with open("sim_sensitivity.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote sim_sensitivity.json")
    return out


if __name__ == "__main__":
    main()
