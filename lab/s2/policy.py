"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue-based autoscaling policy that accounts for arrival rate, backlog drain,
    starting workers (cold start), and scale-down stabilization."""
    current = obs.ready + obs.starting
    cap = max(obs.capacity, 1e-6)

    prev_waiting = mem.get("prev_waiting", 0)
    delta_waiting = obs.waiting - prev_waiting
    mem["prev_waiting"] = obs.waiting

    # Estimate current demand rate (tasks/s): served in last second + queue growth rate
    est_arrival_rate = obs.running + max(0.0, delta_waiting) / DECIDE_EVERY

    # Smooth arrival rate slightly to avoid reacting to 1-step noise while staying responsive
    ema_rate = mem.get("ema_rate", est_arrival_rate)
    alpha = 0.65 if est_arrival_rate > ema_rate else 0.35
    ema_rate = alpha * est_arrival_rate + (1.0 - alpha) * ema_rate
    mem["ema_rate"] = ema_rate

    # Target draining backlog quickly relative to SLO (2s) and decision interval
    drain_rate = obs.waiting / max(2.0, DECIDE_EVERY * 0.6)
    required_rate = max(est_arrival_rate, ema_rate) + drain_rate

    # Total workers needed (ready + starting); sim.py spawns only (desired - current)
    raw_desired = max(MIN_WORKERS, math.ceil(required_rate / cap))

    # Avoid cancelling already-starting workers while queue is non-empty
    if obs.waiting > 0 and raw_desired < current:
        raw_desired = current

    # Scale-down stabilization window scaled with cold_s to avoid thrashing
    cooldown = max(20.0, min(45.0, obs.cold_s * 1.2))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= cooldown]

    if raw_desired < current:
        desired = max(d for _, d in hist)
    else:
        desired = raw_desired

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
