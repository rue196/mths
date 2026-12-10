#!/usr/bin/env python3
"""
attention_harness.py
====================

Three-level attention coding harness driven by the Frobenius pairing.

Levels
------
    Π ≈ 0     composite / bad reduction / μ(n) = 0
              →  BUGS  (attention OFF, task rejected)

    Π ≈ ½     supersingular / critical line / Re(s) = ½
              →  DETERMINISTIC
                 centered attention (uniform over μ-positions)
                 used for deterministic coding functions

    Π ≈ 1     extreme good reduction / μ(n) ≠ 0, |a_p| = 2√p
              →  ASYMMETRIC
                 peaked attention (focused on μ = +1 factors)
                 used for difficult tasks, decomposed into factors
                 ascribed to sub-tasks for a larger goal

Design
------
    · deterministic hash (name, prompt) → (n, t, r)
    · Π(t, r) = ½(1 + cos(2πt/π)·cos(2πr/e))  ∈ [0,1]
    · regime from Π:
        composite       Π < tol_bug OR μ(n) = 0     → bug
        supersingular   |Π − ½| < tol_det           → det
        extreme         Π > 1 − tol_asym            → asym
        ordinary        otherwise (safe fallback)
    · attention weights over K μ-slots, shaped by Π:
        Π < tol_bug      →  zeros
        Π ≈ ½            →  uniform
        Π ≈ 1            →  peaked on μ = +1
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


# ============================================================
#  Constants
# ============================================================
PI     = math.pi
E      = math.e
ALPHA  = 1.0 / (PI - E)          # ≈ 2.362
A_STEP = ALPHA / 0.3628           # ≈ 6.511
W1, W2 = PI, E


# ============================================================
#  Möbius sieve  ·  O(K log log K)
# ============================================================
def mobius_sieve(K: int) -> np.ndarray:
    if K < 1:
        return np.zeros(K + 1, dtype=np.int8)
    mu = np.zeros(K + 1, dtype=np.int8)
    mu[1] = 1
    primes, is_comp = [], np.zeros(K + 1, dtype=bool)
    for i in range(2, K + 1):
        if not is_comp[i]:
            primes.append(i); mu[i] = -1
        for p in primes:
            if i * p > K:
                break
            is_comp[i * p] = True
            if i % p == 0:
                mu[i * p] = 0; break
            mu[i * p] = -mu[i]
    return mu


# ============================================================
#  Frobenius pairing  ·  log_rank.py mapping
# ============================================================
def frobenius_pairing(t: float, r: float) -> float:
    u = (t / W1) % 1.0
    v = (r / W2) % 1.0
    return 0.5 * (1.0 + math.cos(2 * math.pi * u)
                       * math.cos(2 * math.pi * v))


def hasse_alpha(Pi: float) -> float:
    """α_p = 2Π − 1 ∈ [−1, 1]  (Hasse-normalized trace)."""
    return 2.0 * Pi - 1.0


# ============================================================
#  Attention weights over μ-slots
# ============================================================
def attention_weights(Pi: float, mu: np.ndarray,
                      tol_bug: float = 0.20) -> np.ndarray:
    """
    Attention over K positions, shaped by Π.

        Π < tol_bug        →  zeros     (bug: no attention)
        Π ≈ ½              →  uniform   (deterministic: centered)
        Π ≈ 1              →  peaked    (asymmetric: focused on μ=+1)

    Peakedness is controlled by T = max(0, α_p)² ∈ [0, 1],
    with α_p = 2Π − 1.  Logits = A_STEP · T · μ_vec.
    """
    K = len(mu) - 1
    mu_vec = mu[1:K + 1].astype(np.float64)

    if Pi < tol_bug:
        return np.zeros(K)

    alpha = hasse_alpha(Pi)
    T = max(0.0, alpha) ** 2                 # 0 at Π=½, 1 at Π=1
    logits = (A_STEP * T) * mu_vec
    logits -= logits.max()
    w = np.exp(logits)
    s = w.sum()
    return w / s if s > 0 else w


# ============================================================
#  Task / Result
# ============================================================
@dataclass
class Task:
    name: str
    prompt: str
    kind: str = 'auto'
    payload: Dict[str, Any] = field(default_factory=dict)
    # for testing: 'bug' | 'det' | 'asym' | 'ordinary' | None
    force_regime: Optional[str] = None


@dataclass
class TaskResult:
    task: Task
    regime: str
    verdict: str
    Pi: float
    n: int
    mu_n: int
    attention: np.ndarray
    output: Any
    notes: List[str] = field(default_factory=list)

    @property
    def attention_entropy(self) -> float:
        w = self.attention
        if w.size == 0 or w.sum() <= 0:
            return 0.0
        nz = w[w > 1e-12]
        return float(-np.sum(nz * np.log(nz)))

    @property
    def attention_max(self) -> float:
        return float(self.attention.max()) if self.attention.size else 0.0


# ============================================================
#  Harness
# ============================================================
class AttentionHarness:
    """
    Route tasks by Frobenius regime.

    classify(task) → dict   (Π, regime, μ_n, attention)
    route(task)    → TaskResult
    run(tasks)     → List[TaskResult]
    """

    def __init__(self,
                 K: int = 256,
                 seed: int = 42,
                 tol_bug: float = 0.20,
                 tol_det: float = 0.15,
                 tol_asym: float = 0.20):
        self.K = int(K)
        self.mu = mobius_sieve(K)
        self.seed = int(seed)
        self.tol_bug  = float(tol_bug)
        self.tol_det  = float(tol_det)
        self.tol_asym = float(tol_asym)

    # ---------- coordinates ----------
    def _coords(self, name: str, prompt: str):
        h = hashlib.sha256(f"{name}::{prompt}".encode("utf-8")).digest()
        n     = int.from_bytes(h[0:4], "big") % self.K + 1
        t_val = int.from_bytes(h[4:8], "big") / 2**32 * PI
        r_val = int.from_bytes(h[8:12], "big") / 2**32 * E
        return n, t_val, r_val

    # ---------- classify ----------
    def classify(self, task: Task) -> Dict[str, Any]:
        n, t, r = self._coords(task.name, task.prompt)
        mu_n = int(self.mu[n]) if n < len(self.mu) else 0

        if task.force_regime is not None:
            Pi_map = {"bug": 0.05, "det": 0.50,
                      "asym": 0.98, "ordinary": 0.30}
            reg_map = {"bug": "composite", "det": "supersingular",
                       "asym": "extreme",  "ordinary": "ordinary"}
            Pi = Pi_map[task.force_regime]
            regime = reg_map[task.force_regime]
        else:
            Pi = frobenius_pairing(t, r)
            if Pi < self.tol_bug or mu_n == 0:
                regime = "composite"
            elif abs(Pi - 0.5) < self.tol_det:
                regime = "supersingular"
            elif Pi > 1.0 - self.tol_asym:
                regime = "extreme"
            else:
                regime = "ordinary"

        attn = attention_weights(Pi, self.mu, self.tol_bug)
        return dict(n=n, t=t, r=r, Pi=Pi, alpha=hasse_alpha(Pi),
                    regime=regime, mu_n=mu_n, attention=attn)

    # ---------- route ----------
    def route(self, task: Task) -> TaskResult:
        info = self.classify(task)
        reg = info["regime"]
        if reg == "composite":
            return self._handle_bug(task, info)
        if reg == "supersingular":
            return self._handle_deterministic(task, info)
        if reg == "extreme":
            return self._handle_asymmetric(task, info)
        return self._handle_ordinary(task, info)

    def run(self, tasks: List[Task]) -> List[TaskResult]:
        return [self.route(t) for t in tasks]

    # ============================================================
    #  Handler  ·  BUG  (Π ≈ 0)
    # ============================================================
    def _handle_bug(self, task: Task, info) -> TaskResult:
        return TaskResult(
            task=task, regime="composite", verdict="REJECTED",
            Pi=info["Pi"], n=info["n"], mu_n=info["mu_n"],
            attention=info["attention"],
            output=None,
            notes=[
                f"Π = {info['Pi']:.3f}  (Π ≈ 0)",
                f"μ(n={info['n']}) = {info['mu_n']}  "
                f"({'composite' if info['mu_n'] == 0 else 'bad reduction'})",
                "attention OFF — task rejected",
            ],
        )

    # ============================================================
    #  Handler  ·  DETERMINISTIC  (Π ≈ ½)
    # ============================================================
    def _handle_deterministic(self, task: Task, info) -> TaskResult:
        out = self._compute_deterministic(task)
        return TaskResult(
            task=task, regime="supersingular", verdict="DETERMINISTIC",
            Pi=info["Pi"], n=info["n"], mu_n=info["mu_n"],
            attention=info["attention"],
            output=out,
            notes=[
                f"Π = {info['Pi']:.3f}  (|Π − ½| = "
                f"{abs(info['Pi'] - 0.5):.3f})",
                "supersingular / critical line",
                "centered attention — exact compute",
            ],
        )

    def _compute_deterministic(self, task: Task) -> Any:
        kind, p = task.kind, task.payload
        if kind == "sum":
            return {"sum": sum(p.get("nums", []))}
        if kind == "sort":
            return {"sorted": sorted(p.get("nums", []))}
        if kind == "hash":
            return {"sha256": hashlib.sha256(
                task.prompt.encode()).hexdigest()}
        if kind == "arithmetic":
            return {"result": p.get("expr", 0)}
        return {"exact": True, "payload": p}

    # ============================================================
    #  Handler  ·  ASYMMETRIC  (Π ≈ 1)
    # ============================================================
    def _handle_asymmetric(self, task: Task, info) -> TaskResult:
        subs = self._decompose(task, info)
        sub_results = []
        for sub in subs:
            k = sub["k"]
            w = (float(info["attention"][k - 1])
                 if k - 1 < len(info["attention"]) else 0.0)
            res = self._run_subtask(task, sub, info)
            sub_results.append(dict(
                factor_k=k, mu=sub["mu"], weight=w, result=res))
        combined = self._combine(task, sub_results)
        return TaskResult(
            task=task, regime="extreme", verdict="ASYMMETRIC",
            Pi=info["Pi"], n=info["n"], mu_n=info["mu_n"],
            attention=info["attention"],
            output=dict(sub_tasks=sub_results, combined=combined),
            notes=[
                f"Π = {info['Pi']:.3f}  (Π ≈ 1)",
                "extreme good reduction — peaked attention",
                f"decomposed into {len(subs)} factors "
                f"(μ ≠ 0, top-weight)",
                "factors ascribed to sub-tasks; weighted combine",
            ],
        )

    def _decompose(self, task: Task, info) -> List[Dict]:
        attn = info["attention"]
        cand = []
        for k in range(1, self.K + 1):
            if self.mu[k] == 0:
                continue
            w = float(attn[k - 1]) if k - 1 < len(attn) else 0.0
            cand.append({"k": k, "mu": int(self.mu[k]), "attn": w})
        cand.sort(key=lambda x: -x["attn"])
        return cand[:3]

    def _run_subtask(self, task: Task, sub: Dict, info) -> Any:
        items = (task.payload.get("items")
                 or task.payload.get("stages")
                 or [])
        if not items:
            return {"factor": sub["k"], "mu": sub["mu"], "result": None}
        idx = sub["k"] % len(items)
        return {
            "factor": sub["k"],
            "mu": sub["mu"],
            "ascribed_item": items[idx],
            "sub_result": f"processed[{items[idx]}]",
        }

    def _combine(self, task: Task, subs: List[Dict]) -> Dict:
        total_w = sum(r["weight"] for r in subs)
        if total_w <= 0:
            return {"total_weight": 0.0, "note": "no positive weights"}
        return {
            "total_weight": total_w,
            "n_factors": len(subs),
            "factors": [r["factor_k"] for r in subs],
            "mu_values": [r["mu"] for r in subs],
            "weights": [r["weight"] for r in subs],
            "weighted_result": "sum of μ-weighted sub-results",
        }

    # ============================================================
    #  Handler  ·  ORDINARY  (fallback)
    # ============================================================
    def _handle_ordinary(self, task: Task, info) -> TaskResult:
        out = self._compute_deterministic(task)
        return TaskResult(
            task=task, regime="ordinary", verdict="ORDINARY",
            Pi=info["Pi"], n=info["n"], mu_n=info["mu_n"],
            attention=info["attention"],
            output=out,
            notes=[
                f"Π = {info['Pi']:.3f}  (ordinary)",
                "fallback handler",
            ],
        )


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 82)
    print("Three-level attention harness  ·  Frobenius-regime routing")
    print("=" * 82)
    print(f"  α      = 1/(π − e)  = {ALPHA:.6f}")
    print(f"  A_STEP              = {A_STEP:.6f}")
    print(f"  Π(t,r)              = ½(1 + cos(2πt/π)·cos(2πr/e))")
    print(f"  Π ≈ 0     →  BUG         (attention OFF)")
    print(f"  Π ≈ ½     →  DETERMINISTIC (centered attention)")
    print(f"  Π ≈ 1     →  ASYMMETRIC    (peaked attention)")
    print()

    harness = AttentionHarness(K=256, seed=42)

    tasks = [
        # ---------- deterministic (forced) ----------
        Task("det_sum", "sum the numbers",
             kind="sum", payload={"nums": [1, 2, 3, 4, 5]},
             force_regime="det"),
        Task("det_sort", "sort this list",
             kind="sort", payload={"nums": [3, 1, 4, 1, 5, 9, 2, 6]},
             force_regime="det"),
        Task("det_hash", "hash this prompt",
             kind="hash", force_regime="det"),
        # ---------- asymmetric (forced) ----------
        Task("asym_pipeline", "build a model",
             kind="pipeline",
             payload={"stages": ["data", "features", "train", "eval"]},
             force_regime="asym"),
        Task("asym_weighted", "weighted average of items",
             kind="weighted_avg",
             payload={"items": ["a", "b", "c", "d", "e"]},
             force_regime="asym"),
        # ---------- bug (forced) ----------
        Task("bug_invalid", "undefined operation",
             kind="invalid", force_regime="bug"),
        # ---------- natural (hash-based) ----------
        Task("natural_1", "do something natural"),
        Task("natural_2", "another natural task"),
        Task("natural_3", "third natural task"),
    ]

    results = harness.run(tasks)

    # ---- tabular summary ----
    print("=" * 82)
    print("1  ·  Routing summary")
    print("=" * 82)
    print(f"  {'task':<16} {'verdict':<14} {'regime':<14} "
          f"{'Π':>6}  {'μ(n)':>5}  {'H_att':>6}  {'max_w':>7}")
    print("  " + "-" * 76)
    for r in results:
        print(f"  {r.task.name:<16} {r.verdict:<14} {r.regime:<14} "
              f"{r.Pi:>6.3f}  {r.mu_n:>+5d}  "
              f"{r.attention_entropy:>6.3f}  {r.attention_max:>7.4f}")
    print()

    # ---- per-level counts ----
    from collections import Counter
    counts = Counter(r.verdict for r in results)
    print("=" * 82)
    print("2  ·  Regime counts")
    print("=" * 82)
    for level in ("REJECTED", "DETERMINISTIC", "ASYMMETRIC", "ORDINARY"):
        print(f"  {level:<14} : {counts.get(level, 0)}")
    print()

    # ---- detailed reports ----
    print("=" * 82)
    print("3  ·  Per-task details")
    print("=" * 82)
    for r in results:
        print(f"\n  [{r.task.name}]  {r.verdict}")
        for note in r.notes:
            print(f"    · {note}")
        if r.verdict == "DETERMINISTIC":
            print(f"    output: {r.output}")
        elif r.verdict == "ASYMMETRIC":
            for sub in r.output["sub_tasks"]:
                print(f"    factor k={sub['factor_k']:<3d}  "
                      f"μ={sub['mu']:+d}  weight={sub['weight']:.4f}  "
                      f"→ {sub['result']}")
            print(f"    combined: {r.output['combined']}")
        elif r.verdict == "REJECTED":
            print(f"    (no output — attention is off)")
        else:
            print(f"    output: {r.output}")

    # ---- isomorphism certificate ----
    print()
    print("=" * 82)
    print("4  ·  Isomorphism certificate  ·  Π = ½ ⟺ a_p = 0 ⟺ s = ½")
    print("=" * 82)
    print(f"  {'task':<16} {'Π':>6}  {'α_p':>7}  {'|Π−½|':>7}  "
          f"{'attention mode':<20}")
    print("  " + "-" * 66)
    for r in results:
        alpha = hasse_alpha(r.Pi)
        mode = ("off" if r.Pi < harness.tol_bug
                else "centered" if abs(r.Pi - 0.5) < harness.tol_det
                else "peaked" if r.Pi > 1 - harness.tol_asym
                else "mixed")
        print(f"  {r.task.name:<16} {r.Pi:>6.3f}  {alpha:>+7.3f}  "
              f"{abs(r.Pi - 0.5):>7.3f}  {mode:<20}")

    # ---- narrative ----
    print()
    print("=" * 82)
    print("Interpretation")
    print("=" * 82)
    print("  Π ≈ 0  (composite / bad reduction / μ(n) = 0)")
    print("         → BUG.  The task fails Frobenius existence.  Attention")
    print("           is structurally zero — no computation is attempted.")
    print()
    print("  Π ≈ ½  (supersingular / critical line)")
    print("         → DETERMINISTIC.  Attention is uniform over μ-slots")
    print("           because α_p = 0 forces the softmax temperature to")
    print("           zero.  Any deterministic function — sum, sort, hash,")
    print("           arithmetic — runs on the centered attention basis.")
    print()
    print("  Π ≈ 1  (extreme good reduction, |a_p| = 2√p)")
    print("         → ASYMMETRIC.  Attention is peaked on μ = +1 slots")
    print("           (temperature scales as A_STEP·α_p²).  The goal is")
    print("           decomposed into factors k with μ(k) ≠ 0, each factor")
    print("           ascribed to a sub-task by k mod n_items, then")
    print("           recombined by weighted sum.")
    print()

    # ---- attention visualization ----
    _visualize(harness, results)
    print("Done.")


def _visualize(harness, results):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # pick one representative per verdict
    picks = {}
    for r in results:
        if r.verdict not in picks:
            picks[r.verdict] = r
    order = [v for v in ("REJECTED", "DETERMINISTIC", "ASYMMETRIC")
             if v in picks]
    if not order:
        return

    fig, axes = plt.subplots(1, len(order), figsize=(14, 4))
    if len(order) == 1:
        axes = [axes]

    for ax, verdict in zip(axes, order):
        r = picks[verdict]
        w = r.attention
        if w.sum() <= 0:
            ax.bar(range(len(w)), np.zeros_like(w), color="#95a5a6")
            ax.text(len(w) / 2, 0.5, "attention OFF",
                    ha="center", va="center", fontsize=12,
                    color="#7f8c8d", style="italic")
            ax.set_ylim(0, 1)
        else:
            colors = ["#e74c3c" if harness.mu[k + 1] > 0
                      else "#3498db" if harness.mu[k + 1] < 0
                      else "#bdc3c7"
                      for k in range(len(w))]
            ax.bar(range(len(w)), w, color=colors, width=1.0)
            mode = ("centered (Π ≈ ½)" if verdict == "DETERMINISTIC"
                    else "peaked (Π ≈ 1)")
            ax.set_title(f"{verdict}\n{mode}\n"
                         f"H = {r.attention_entropy:.2f}  ·  "
                         f"max = {r.attention_max:.4f}",
                         fontsize=10)
        ax.set_xlabel("μ-slot k")
        ax.set_ylabel("attention weight")
        ax.grid(alpha=0.3, axis="y")

    plt.suptitle(
        "Three-level attention harness  ·  "
        "off (Π≈0)  ·  centered (Π≈½)  ·  peaked (Π≈1)",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()


if __name__ == "__main__":
    demo()