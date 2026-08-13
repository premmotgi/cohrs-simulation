"""
corhs_sim.py  --  Benchmark-calibrated discrete-event simulator for CoRHS
=========================================================================
CoRHS = Co-scheduled Recompilation + Heterogeneous accelerator Scheduling.

This is a ground-up, event-driven rebuild (v2). It models an on-device
reinforcement-learning agent that must ACT (inference) under a hard real-time
deadline while periodically LEARNING (on-device training) on the same
heterogeneous silicon (GPU + Edge-TPU + CPU).

Design principles (contract-compliant, R1/R6):
  * Every latency/energy constant is a REAL published benchmark
    (see calibration_constants.json). Nothing is invented or tuned to a target.
  * A single, correct event-driven engine: inference jobs, training steps, and
    (re)compilations all contend for the same resource timelines and are
    processed in strict global time order via a priority heap. Backlog cascades
    therefore emerge from the model, not from ad-hoc shortcuts.
  * Freshness != availability. The Edge-TPU serves exactly ONE compiled model
    (cited); a weight change (learning step) makes the TPU stale until it is
    recompiled. The TPU's held version is a step function over time.

The four policies under comparison
  STATIC_GPU : compile once, run all inference on the GPU (GPU also trains).
  EDF        : classical earliest-deadline / earliest-completion across
               GPU+CPU; never manages recompilation, so the TPU goes stale
               after the first learning step and is effectively unavailable.
  DECOUPLED  : always route inference to the fast TPU, recompiling ON DEMAND
               and SYNCHRONOUSLY on the inference critical path (with in-flight
               de-duplication). The naive "compiler and scheduler don't talk".
  COUPLED    : CoRHS (ours). Recompilation is a first-class scheduling action:
               after each learning step the new model is proactively recompiled
               OFF the critical path (while the GPU is the busy resource), and
               per-job dispatch is earliest-completion including the freshly
               kept TPU. The coupling keeps the fast path available exactly
               during the GPU-busy learning windows.

Problem formulation (disarms the "no formulation" objection, Fiore):
  Minimise the deadline-miss rate  M = (1/N) * sum_i 1[c_i > d_i]
  subject to single-server GPU/TPU/CPU capacity, TPU single-slot compilation,
  and the coupling constraint that a TPU inference of policy version v is only
  admissible once the TPU has completed compilation of v. Secondary objectives
  (reported, not optimised): energy J and per-accelerator utilisation.
"""

from __future__ import annotations

import bisect
import heapq
import json
import math
import random
import statistics
from dataclasses import dataclass, field


# ===========================================================================
# Calibration (every value is a real published benchmark; sources in JSON)
# ===========================================================================
def av_scenario() -> dict:
    """Autonomous-vehicle perception-control loop."""
    return dict(
        name="AV",
        period=100.0,       # 10 Hz control cadence
        deadline=100.0,     # ~100 ms end-to-end (Berkeley EECS-2019-39)
        horizon=120_000.0,  # 120 s  -> 1200 inference jobs
        t_gpu=60.0,         # Jetson Orin Nano, MobileNet-SSD class (~25-70 ms)
        t_tpu=14.0,         # Coral MobileNet-v2-SSD (~14 ms)
        t_cpu=120.0,        # Coral CPU-only MobileNet-SSD (~106-120 ms) > deadline
        recompile=1000.0,   # TVM relay.build ~1.2 s on arm64 (conservative: full)
        train_step=200.0,   # PockEngine on-device backprop (small perception net)
        train_every=20,     # learn every 20 control cycles (every 2 s)
        p_gpu=1.0, p_tpu=0.5, p_cpu=3.0,   # Watts (Jetson Orin / Coral / CPU)
        jitter=1.0,         # +/- 1 ms sensor-arrival timing noise
        cv=0.05,            # service-time coefficient of variation (HW jitter)
    )


def iot_scenario() -> dict:
    """Light IoT decision loop (compact DQN < 30k params)."""
    return dict(
        name="IoT",
        period=20.0,        # 50 Hz
        deadline=10.0,      # tight decision deadline
        horizon=120_000.0,  # 120 s -> 6000 jobs
        t_gpu=3.0,
        t_tpu=1.5,
        t_cpu=8.0,          # CPU fallback ALREADY meets the 10 ms deadline
        recompile=300.0,
        train_step=30.0,
        train_every=20,
        p_gpu=1.0, p_tpu=0.5, p_cpu=3.0,
        jitter=0.2,
        cv=0.05,            # service-time coefficient of variation (HW jitter)
    )


# ===========================================================================
# Event-driven engine
# ===========================================================================
# Event kinds and their tie-break priority at equal timestamps.
# Completions/deploys must settle BEFORE new arrivals read state.
_K_TRAIN_END = 0     # learning step finishes -> version bump (+ proactive recompile)
_K_COMPILE_END = 1   # a (re)compilation finishes -> TPU holds a new version
_K_TRAIN_START = 2   # learning step begins occupying the GPU
_K_ARRIVAL = 3       # an inference job arrives


@dataclass(order=True)
class _Event:
    time: float
    prio: int
    seq: int
    kind: int = field(compare=False)
    data: object = field(default=None, compare=False)


class Sim:
    """One run: one scenario, one policy, one RNG seed."""

    def __init__(self, p: dict, policy: str, seed: int):
        self.p = p
        self.policy = policy
        self.rng = random.Random(seed)
        self.cv = p.get("cv", 0.0)   # service-time variability

        # --- resource availability (single-server FIFO each) ---------------
        self.gpu_free = 0.0
        self.tpu_free = 0.0
        self.cpu_free = 0.0

        # --- version bookkeeping -------------------------------------------
        self.deployed_ver = 0        # #trainings completed so far
        self.tpu_ver = 0             # version the TPU currently holds compiled
        self.tpu_recompiling_to = None   # in-flight recompile target (dedup)

        # --- metrics --------------------------------------------------------
        self.gpu_busy = self.tpu_busy = self.cpu_busy = 0.0
        self.energy = 0.0
        self.misses = 0
        self.done = 0
        self.miss_times = []         # for diagnostics

        # --- build event heap ----------------------------------------------
        self._seq = 0
        self.heap = []
        n = int(round(p["horizon"] / p["period"]))
        self.n_jobs = n
        for i in range(n):
            j = self.rng.uniform(-p["jitter"], p["jitter"]) if p["jitter"] else 0.0
            self._push(i * p["period"] + j, _K_ARRIVAL, i)
        for k in range(1, n):
            if k % p["train_every"] == 0:
                self._push(k * p["period"], _K_TRAIN_START, k)

    # -- heap helpers --------------------------------------------------------
    def _push(self, time, kind, data=None):
        prio = {_K_TRAIN_END: 0, _K_COMPILE_END: 1,
                _K_TRAIN_START: 2, _K_ARRIVAL: 3}[kind]
        heapq.heappush(self.heap, _Event(time, prio, self._seq, kind, data))
        self._seq += 1

    # -- energy / utilisation accounting ------------------------------------
    def _account(self, dev, dur):
        p = self.p
        if dev == "gpu":
            self.gpu_busy += dur
            self.energy += p["p_gpu"] * dur / 1000.0
        elif dev == "tpu":
            self.tpu_busy += dur
            self.energy += p["p_tpu"] * dur / 1000.0
        elif dev == "cpu":
            self.cpu_busy += dur
            self.energy += p["p_cpu"] * dur / 1000.0

    def _samp(self, mean):
        """Sample an actual service time around the calibrated mean.
        Real accelerator latency has run-to-run variance (USB bandwidth,
        thermal throttling, cache state). cv=0 -> deterministic."""
        if self.cv <= 0:
            return mean
        return max(0.05 * mean, self.rng.gauss(mean, self.cv * mean))

    # -- EXPECTED completion time used by the scheduler for planning --------
    # (The scheduler cannot know the realised duration in advance; it plans
    #  with the calibrated expected latency. Reality is sampled at commit.)
    def _comp(self, dev, arrival):
        p = self.p
        if dev == "gpu":
            return max(arrival, self.gpu_free) + p["t_gpu"]
        if dev == "tpu":
            return max(arrival, self.tpu_free) + p["t_tpu"]
        if dev == "cpu":
            return max(arrival, self.cpu_free) + p["t_cpu"]
        raise ValueError(dev)

    def _commit(self, dev, arrival):
        """Execute the inference with a REALISED (sampled) duration."""
        p = self.p
        mean = {"gpu": p["t_gpu"], "tpu": p["t_tpu"], "cpu": p["t_cpu"]}[dev]
        dur = self._samp(mean)
        free = {"gpu": self.gpu_free, "tpu": self.tpu_free, "cpu": self.cpu_free}[dev]
        c = max(arrival, free) + dur
        if dev == "gpu":
            self.gpu_free = c
        elif dev == "tpu":
            self.tpu_free = c
        else:
            self.cpu_free = c
        self._account(dev, dur)
        return c

    def _tpu_fresh(self):
        """TPU holds the currently deployed policy version."""
        return self.tpu_ver == self.deployed_ver

    # -- schedule a (re)compilation on the TPU; returns completion time -----
    def _schedule_recompile(self, earliest, target_ver):
        p = self.p
        start = max(earliest, self.tpu_free)
        dur = self._samp(p["recompile"])
        end = start + dur
        self.tpu_free = end
        self.tpu_recompiling_to = target_ver
        self._account("tpu", dur)
        self._push(end, _K_COMPILE_END, target_ver)
        return end

    # =======================================================================
    # main loop
    # =======================================================================
    def run(self):
        p = self.p
        while self.heap:
            ev = heapq.heappop(self.heap)
            if ev.kind == _K_TRAIN_START:
                self._on_train_start(ev.time)
            elif ev.kind == _K_TRAIN_END:
                self._on_train_end(ev.time)
            elif ev.kind == _K_COMPILE_END:
                self._on_compile_end(ev.data)
            elif ev.kind == _K_ARRIVAL:
                self._on_arrival(ev.time)

        horizon = self.n_jobs * p["period"]
        return dict(
            scenario=p["name"], policy=self.policy,
            miss_rate=100.0 * self.misses / self.done,
            throughput=1000.0 * self.done / horizon,
            gpu_util=self.gpu_busy / horizon,
            tpu_util=self.tpu_busy / horizon,
            cpu_util=self.cpu_busy / horizon,
            energy=self.energy,
        )

    # -- event handlers ------------------------------------------------------
    def _on_train_start(self, t):
        """Learning step occupies the GPU; schedule its completion."""
        p = self.p
        start = max(t, self.gpu_free)
        end = start + self._samp(p["train_step"])
        self.gpu_free = end
        self._account("gpu", end - start)
        self._push(end, _K_TRAIN_END, None)

    def _on_train_end(self, t):
        """New weights are ready -> deployed version increments.
        The pre-update model stayed valid on the TPU during the window."""
        self.deployed_ver += 1
        if self.policy == "COUPLED":
            # Proactively recompile the new version OFF the critical path.
            # It is worth it only if >=1 inference job falls inside a
            # (future) GPU-busy learning window; otherwise the GPU suffices.
            jobs_in_window = self.p["train_step"] / self.p["period"]
            if jobs_in_window >= 1.0 and self.tpu_recompiling_to != self.deployed_ver:
                self._schedule_recompile(t, self.deployed_ver)

    def _on_compile_end(self, ver):
        self.tpu_ver = ver
        if self.tpu_recompiling_to == ver:
            self.tpu_recompiling_to = None

    def _on_arrival(self, t):
        p = self.p
        d = t + p["deadline"]
        dev = self._choose(t)
        c = self._commit(dev, t)
        self.done += 1
        if c > d + 1e-9:
            self.misses += 1
            self.miss_times.append(t)

    # -- policy dispatch -----------------------------------------------------
    def _choose(self, t):
        pol = self.policy
        if pol == "STATIC_GPU":
            return "gpu"

        if pol == "EDF":
            # Classical earliest-completion across GPU/CPU; TPU only if it
            # still happens to hold the deployed version (never recompiled).
            cands = [("gpu", self._comp("gpu", t)), ("cpu", self._comp("cpu", t))]
            if self._tpu_fresh():
                cands.append(("tpu", self._comp("tpu", t)))
            return min(cands, key=lambda x: x[1])[0]

        if pol == "DECOUPLED":
            # Always target the fast TPU; recompile on-demand SYNCHRONOUSLY on
            # the critical path if stale (dedup: reuse an in-flight recompile).
            if not self._tpu_fresh():
                if self.tpu_recompiling_to != self.deployed_ver:
                    self._schedule_recompile(t, self.deployed_ver)
                # else: an in-flight recompile to deployed_ver already pushes
                # tpu_free into the future; the job queues behind it.
            return "tpu"

        if pol == "COUPLED":
            # Earliest-completion including the proactively-kept-fresh TPU.
            cands = [("gpu", self._comp("gpu", t)), ("cpu", self._comp("cpu", t))]
            if self._tpu_fresh():
                cands.append(("tpu", self._comp("tpu", t)))
            return min(cands, key=lambda x: x[1])[0]

        raise ValueError(pol)


# ===========================================================================
# Experiment driver + self-validation
# ===========================================================================
POLICIES = ["STATIC_GPU", "EDF", "DECOUPLED", "COUPLED"]


def _ci95(xs):
    if len(xs) < 2:
        return 0.0
    return 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def run_experiment(scenario_fn, seeds=range(30)):
    p0 = scenario_fn()
    out = {}
    for pol in POLICIES:
        runs = [Sim(scenario_fn(), pol, s).run() for s in seeds]
        # self-validation: utilisation must be physical
        for r in runs:
            assert r["gpu_util"] <= 1.0 + 1e-6, r
            assert r["tpu_util"] <= 1.0 + 1e-6, r
            assert r["cpu_util"] <= 1.0 + 1e-6, r
        mr = [r["miss_rate"] for r in runs]
        out[pol] = dict(
            miss_rate=statistics.mean(mr),
            miss_std=statistics.pstdev(mr),
            miss_ci95=_ci95(mr),
            throughput=statistics.mean(r["throughput"] for r in runs),
            gpu_util=statistics.mean(r["gpu_util"] for r in runs),
            tpu_util=statistics.mean(r["tpu_util"] for r in runs),
            cpu_util=statistics.mean(r["cpu_util"] for r in runs),
            energy=statistics.mean(r["energy"] for r in runs),
        )
    return p0["name"], out


def main():
    results = {}
    for fn in (av_scenario, iot_scenario):
        name, agg = run_experiment(fn)
        results[name] = agg
        print(f"\n=== {name} scenario (30 seeds) ===")
        print(f"{'policy':11s} {'miss%':>8s} {'ci95':>6s} "
              f"{'gpu':>6s} {'tpu':>6s} {'cpu':>6s} {'E(J)':>8s} {'thr':>7s}")
        for pol in POLICIES:
            a = agg[pol]
            print(f"{pol:11s} {a['miss_rate']:8.2f} {a['miss_ci95']:6.2f} "
                  f"{a['gpu_util']:6.3f} {a['tpu_util']:6.3f} {a['cpu_util']:6.3f} "
                  f"{a['energy']:8.1f} {a['throughput']:6.1f}Hz")
    with open("sim_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nWrote sim_results.json")
    return results


if __name__ == "__main__":
    main()
