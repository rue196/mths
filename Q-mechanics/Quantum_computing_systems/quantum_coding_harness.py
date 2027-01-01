#!/usr/bin/env python3
"""
algebraic_transcendental_harness.py
====================================

Coding harness that splits code into two sectors:

  ALGEBRAIC      (|0⟩) — deterministic, pure, bit-verifiable
  TRANSCENDENTAL (|1⟩) — probabilistic / seeded / path-dependent

Contract enforced per sector
----------------------------
  ALGEBRAIC:
    * determinism      (repeat call → bit-identical)
    * purity           (AST: no random/secrets/urandom)
    * invariant suite  (known values, identities, bounds)
    * finiteness       (no NaN / Inf)

  TRANSCENDENTAL:
    * reproducibility  (same seed → same output)
    * asymmetry        (different seeds → different outputs)
    * invariant suite  (distribution properties)

Bug avoidance + detection
-------------------------
  * Mutation testing: inject bugs, verify the test suite catches them
  * Asymmetric holes: a mutation with 0 < catch_rate < 1 means the
    test suite leaks (some seeds escape)
  * Boundary sweep: run at K=0, 1, 2, large → catch edge-case bugs

Known asymmetric bug in reference code (this harness demonstrates it)
---------------------------------------------------------------------
  generate_shocks(_, K=1, ...)   →  std(single element) = 0
                                   →  normalization silently skipped
                                   →  output NOT unit-variance
"""

import math
import ast
import inspect
import functools
import numpy as np


# ============================================================
# SECTOR TAGS
# ============================================================

ALGEBRAIC = 'algebraic'
TRANSCENDENTAL = 'transcendental'


def algebraic(fn):
    fn._sector = ALGEBRAIC
    return fn


def transcendental(fn):
    fn._sector = TRANSCENDENTAL
    return fn


# ============================================================
# FUNCTIONS UNDER TEST
# (inlined from OK_log_K_ugc_mandel.py + qudratic_port.py)
# ============================================================

@algebraic
def mobius_sieve(K):
    mu = np.zeros(K + 1, dtype=np.int8)
    if K >= 1:
        mu[1] = 1
    primes, comp = [], np.zeros(K + 1, dtype=bool)
    for i in range(2, K + 1):
        if not comp[i]:
            primes.append(i); mu[i] = -1
        for p in primes:
            if i * p > K: break
            comp[i * p] = True
            if i % p == 0: mu[i * p] = 0; break
            mu[i * p] = -mu[i]
    return mu


@algebraic
def harmonic_numbers(K):
    H = np.zeros(K + 1)
    if K >= 1: H[1] = 1.0
    for n in range(2, K + 1):
        H[n] = H[n - 1] + 1.0 / n
    return H


@algebraic
def mu_convolution_H(K):
    mu = mobius_sieve(K)
    H = harmonic_numbers(K)
    F = np.zeros(K + 1)
    for d in range(1, K + 1):
        if mu[d] == 0: continue
        md = int(mu[d])
        for m in range(1, K // d + 1):
            F[d * m] += md * H[m]
    return F, mu, H


@algebraic
def A_of_n(n):
    ALPHA = 1.0 / (math.pi - math.e)
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


@algebraic
def finite_step_central(n):
    if n < 2:
        return 0.0
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


@algebraic
def bloch_yb_zb(a, b):
    n2 = a * a + b * b
    if n2 <= 0:
        return 0.0, 1.0
    y_b = -2.0 * a * b / n2
    z_b = (a * a - b * b) / n2
    return y_b, z_b


@algebraic
def p_complex(v):
    if v <= 0:
        return 0j
    return complex(math.cos(math.log(v)), math.sin(math.log(v))) / v


@algebraic
def M_trace(x, y):
    return p_complex(x) + p_complex(y)


@algebraic
def generate_shocks(mu_sieve, K, a, b, c):
    """From qudratic_port.py.
    KNOWN ASYMMETRIC BUG: at K=1, std of single element = 0,
    the `if std > 0` guard silently skips normalization,
    so output is NOT unit-variance (only at K=1).
    """
    DENSITY = 6.0 / (math.pi ** 2)
    shock = np.zeros(K)
    for n in range(1, K + 1):
        m = mu_sieve[n]
        if m != 0:
            theta = a * n * n + b * n + c
            shock[n - 1] = m * math.cos(theta) / DENSITY
    std = np.std(shock)
    if std > 0:
        shock /= std
    return shock


@transcendental
def simulate_mc(K=24, n_paths=100, seed=42, n_assets=4):
    """Mini Monte Carlo GBM. Uses rng → transcendental."""
    rng = np.random.default_rng(seed)
    mus = np.array([0.10, 0.08, 0.05, 0.03])
    sigmas = np.array([0.20, 0.15, 0.16, 0.06])
    w = np.array([0.40, 0.20, 0.20, 0.20])
    w /= w.sum()
    drift = mus / 12 - 0.5 * sigmas ** 2 / 12
    vol = sigmas / math.sqrt(12)
    Z = rng.standard_normal((n_paths, K, n_assets))
    log_returns = drift + vol * Z
    port_paths = np.ones((n_paths, K + 1))
    for t in range(K):
        port_ret = np.einsum('j,ijk->ik', w, log_returns[:, t:t + 1, :])[:, 0]
        port_paths[:, t + 1] = port_paths[:, t] * (1.0 + port_ret)
    return port_paths.mean(axis=0)


# ============================================================
# HARNESS
# ============================================================

class Harness:
    def __init__(self):
        self.functions = {}
        self.results = []
        self.mutation_results = []
        self.code_bugs = []          # bugs found in reference code

    def register(self, name, fn, invariants, args=(),
                 known_bugs=(), seed_param='seed'):
        """
        known_bugs = set of invariant names that are EXPECTED to fail
                     (documented asymmetric bugs in the reference code)
        """
        sector = getattr(fn, '_sector', None)
        if sector not in (ALGEBRAIC, TRANSCENDENTAL):
            raise ValueError(f"{name} missing @algebraic/@transcendental tag")
        self.functions[name] = {
            'fn': fn,
            'sector': sector,
            'invariants': invariants,
            'args': args,
            'known_bugs': set(known_bugs),
            'seed_param': seed_param,
        }

    # ---------- helpers ----------

    def _add(self, test_name, passed, detail="", func_name=None):
        self.results.append({
            'test': test_name, 'passed': passed,
            'detail': detail, 'func': func_name,
        })
        if (not passed and func_name and
                test_name.startswith(func_name + ':')):
            inv_name = test_name.split(':', 1)[1]
            spec = self.functions.get(func_name, {})
            if inv_name in spec.get('known_bugs', set()):
                self.code_bugs.append({
                    'function': func_name,
                    'invariant': inv_name,
                    'detail': detail,
                })

    # ---------- algebraic checks ----------

    def _check_determinism(self, name, fn, args):
        try:
            r1 = fn(*args)
            r2 = fn(*args)
            if isinstance(r1, np.ndarray):
                ok = np.array_equal(r1, r2)
            elif isinstance(r1, tuple):
                ok = all(
                    np.array_equal(x, y) if isinstance(x, np.ndarray)
                    else x == y
                    for x, y in zip(r1, r2)
                )
            else:
                ok = (r1 == r2)
            self._add(f"{name}:determinism", ok,
                      "" if ok else "repeat call differs", name)
        except Exception as e:
            self._add(f"{name}:determinism", False, str(e), name)

    def _check_purity(self, name, fn):
        try:
            src = inspect.getsource(fn)
        except OSError:
            self._add(f"{name}:purity", True, "source unavailable", name)
            return
        try:
            tree = ast.parse(src)
        except SyntaxError:
            self._add(f"{name}:purity", True, "parse failed", name)
            return

        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ('random', 'secrets') or 'urandom' in alias.name:
                        violations.append(f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module in ('random', 'secrets'):
                    violations.append(f"from {node.module}")
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name):
                    if node.value.id in ('random', 'secrets', 'urandom'):
                        violations.append(f"{node.value.id}.{node.attr}")
                    if node.value.id in ('np', 'numpy') and node.attr == 'random':
                        violations.append(f"{node.value.id}.random")

        ok = len(violations) == 0
        self._add(f"{name}:purity", ok,
                  "" if ok else f"violations: {violations}", name)

    def _check_invariants(self, name, fn, invariants):
        for inv_name, inv in invariants.items():
            try:
                ok = bool(inv(fn, None))
                self._add(f"{name}:{inv_name}", ok,
                          "" if ok else "invariant failed", name)
            except Exception as e:
                self._add(f"{name}:{inv_name}", False,
                          f"{type(e).__name__}: {e}", name)

    def _check_finite(self, name, fn, args):
        try:
            r = fn(*args)
            if isinstance(r, np.ndarray):
                ok = bool(np.all(np.isfinite(r)))
            elif isinstance(r, tuple):
                ok = all(
                    bool(np.all(np.isfinite(x))) if isinstance(x, np.ndarray)
                    else math.isfinite(x) if isinstance(x, (int, float))
                    else True
                    for x in r
                )
            elif isinstance(r, (int, float, complex)):
                ok = (math.isfinite(r.real) and
                      (not isinstance(r, complex) or math.isfinite(r.imag)))
            else:
                ok = True
            self._add(f"{name}:finite", ok,
                      "" if ok else "NaN/Inf detected", name)
        except Exception as e:
            self._add(f"{name}:finite", False, str(e), name)

    # ---------- transcendental checks ----------

    def _check_reproducibility(self, name, fn, seed_param):
        try:
            r1 = fn(**{seed_param: 42})
            r2 = fn(**{seed_param: 42})
            if isinstance(r1, np.ndarray):
                ok = np.array_equal(r1, r2)
            else:
                ok = (r1 == r2)
            self._add(f"{name}:reproducible", ok,
                      "" if ok else "same seed → different output", name)
        except Exception as e:
            self._add(f"{name}:reproducible", False, str(e), name)

    def _check_asymmetry(self, name, fn, seed_param, n_seeds=20):
        outputs = []
        for s in range(n_seeds):
            try:
                r = fn(**{seed_param: s})
                outputs.append(repr(r))
            except Exception:
                outputs.append('ERROR')
        unique = len(set(outputs))
        ok = unique >= max(2, n_seeds // 2)
        self._add(f"{name}:asymmetry", ok,
                  f"{unique}/{n_seeds} unique" if not ok else "", name)

    # ---------- run all ----------

    def run(self):
        for name, spec in self.functions.items():
            fn = spec['fn']
            sector = spec['sector']
            invs = spec['invariants']
            args = spec['args']
            seed_param = spec['seed_param']

            if sector == ALGEBRAIC:
                self._check_determinism(name, fn, args)
                self._check_purity(name, fn)
                self._check_invariants(name, fn, invs)
                self._check_finite(name, fn, args)
            else:
                self._check_reproducibility(name, fn, seed_param)
                self._check_asymmetry(name, fn, seed_param)
                self._check_invariants(name, fn, invs)

    # ---------- mutation testing ----------

    def mutation_test(self, name, mutators, n_seeds=10):
        spec = self.functions[name]
        fn = spec['fn']
        sector = spec['sector']
        invs = spec['invariants']
        seed_param = spec['seed_param']

        for mut_name, mutator in mutators.items():
            buggy = mutator(fn, seed_param)
            per_inv = {}
            for inv_name, inv in invs.items():
                if sector == ALGEBRAIC:
                    seeds = [None]
                else:
                    seeds = list(range(n_seeds))
                n_caught = 0
                for s in seeds:
                    try:
                        ok = bool(inv(buggy, s))
                        if not ok:
                            n_caught += 1
                    except Exception:
                        n_caught += 1
                per_inv[inv_name] = n_caught / len(seeds) if seeds else 0.0

            max_catch = max(per_inv.values()) if per_inv else 0.0
            if max_catch == 1.0:
                status = 'caught'
            elif max_catch == 0.0:
                status = 'blind'
            else:
                status = 'partial'

            self.mutation_results.append({
                'function': name, 'mutation': mut_name,
                'per_inv': per_inv, 'max_catch': max_catch,
                'status': status, 'sector': sector,
            })

    # ---------- report ----------

    def report(self):
        print("=" * 74)
        print("HARNESS REPORT")
        print("=" * 74)
        print()

        # ---- functional tests grouped by function ----
        by_func = {}
        for r in self.results:
            by_func.setdefault(r['func'], []).append(r)

        n_pass_total = sum(1 for r in self.results if r['passed'])
        n_total = len(self.results)
        print(f"FUNCTIONAL TESTS: {n_pass_total}/{n_total} passed\n")

        for func, tests in by_func.items():
            sector = self.functions[func]['sector']
            tag = f"[{sector[:4].upper()}]"
            n_pass = sum(1 for r in tests if r['passed'])
            n_known = len(self.functions[func]['known_bugs'])
            suffix = f"  ({n_known} known bug(s) expected)" if n_known else ""
            print(f"  {tag} {func}: {n_pass}/{len(tests)}{suffix}")
            for r in tests:
                if not r['passed']:
                    inv_name = r['test'].split(':', 1)[1]
                    marker = "BUG FOUND" if inv_name in self.functions[func]['known_bugs'] else "FAIL"
                    print(f"      ✗ [{marker}] {r['test']}: {r['detail']}")

        print()
        print(f"Known code bugs detected: {len(self.code_bugs)}")
        for b in self.code_bugs:
            print(f"  • {b['function']}:{b['invariant']}  — {b['detail']}")
        print()

        # ---- mutation testing ----
        if self.mutation_results:
            print("=" * 74)
            print("MUTATION TESTING")
            print("=" * 74)
            print()
            print(f"{'Function':<22} {'Mutation':<22} {'Sector':<6} {'Status':<10} {'Max':>6}")
            print("-" * 74)
            n_caught = n_blind = n_partial = 0
            for mr in self.mutation_results:
                st = mr['status']
                if st == 'caught':
                    n_caught += 1
                    label = '✓ CAUGHT'
                elif st == 'blind':
                    n_blind += 1
                    label = '✗ BLIND'
                else:
                    n_partial += 1
                    label = '⚠ PARTIAL'
                print(f"{mr['function']:<22} {mr['mutation']:<22} "
                      f"{mr['sector'][:4]:<6} {label:<10} "
                      f"{mr['max_catch']*100:>5.0f}%")
            print()
            print(f"Summary:  {n_caught} caught · {n_blind} blind · {n_partial} partial")
            if n_blind:
                print(f"\n✗ {n_blind} blind mutation(s) — test suite holes")
            if n_partial:
                print(f"\n⚠ {n_partial} partial mutation(s) — asymmetric holes")
                for mr in self.mutation_results:
                    if mr['status'] == 'partial':
                        print(f"    {mr['function']}/{mr['mutation']}: "
                              f"catch={mr['max_catch']*100:.0f}%  "
                              f"per-invariant={mr['per_inv']}")

        print()
        print("=" * 74)
        all_pass = (n_pass_total == n_total)
        return all_pass and n_blind == 0 and n_partial == 0


# ============================================================
# MUTATORS
# ============================================================

def _mut_apply(fn, transform, seed_param):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        r = fn(*args, **kwargs)
        return transform(r)
    return wrapper


def mut_swap_sign(fn, seed_param):
    """Flip sign of scalars/tuples."""
    def t(r):
        if isinstance(r, (int, float)):
            return -r
        if isinstance(r, tuple):
            return tuple(-x if isinstance(x, (int, float)) else x for x in r)
        return r
    return _mut_apply(fn, t, seed_param)


def mut_off_by_one(fn, seed_param):
    """Shift arrays by one (off-by-one bug)."""
    def t(r):
        if isinstance(r, np.ndarray):
            return np.roll(r, 1)
        if isinstance(r, tuple):
            return tuple(
                np.roll(x, 1) if isinstance(x, np.ndarray) else x
                for x in r
            )
        return r
    return _mut_apply(fn, t, seed_param)


def mut_wrong_length(fn, seed_param):
    """Append one element (array length bug)."""
    def t(r):
        if isinstance(r, np.ndarray):
            return np.concatenate([r, [0.0]])
        if isinstance(r, tuple):
            return tuple(
                np.concatenate([x, [0.0]]) if isinstance(x, np.ndarray) else x
                for x in r
            )
        return r
    return _mut_apply(fn, t, seed_param)


def mut_ignore_seed(fn, seed_param):
    """Force seed=0 (breaks seed sensitivity)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if seed_param in kwargs:
            kwargs[seed_param] = 0
        return fn(*args, **kwargs)
    return wrapper


# ============================================================
# DEMO
# ============================================================

def demo():
    h = Harness()

    # ---- Algebraic functions with invariants ----
    h.register(
        'mobius_sieve', mobius_sieve, args=(20,),
        invariants={
            'μ(1)=1':  lambda f, s: f(20)[1] == 1,
            'μ(2)=-1': lambda f, s: f(20)[2] == -1,
            'μ(4)=0':  lambda f, s: f(20)[4] == 0,
            'μ(6)=1':  lambda f, s: f(20)[6] == 1,
            'μ(30)=-1': lambda f, s: f(40)[30] == -1,
            'len=K+1': lambda f, s: len(f(20)) == 21,
        },
    )

    h.register(
        'harmonic_numbers', harmonic_numbers, args=(20,),
        invariants={
            'H(1)=1':   lambda f, s: abs(f(20)[1] - 1.0) < 1e-14,
            'H(2)=1.5': lambda f, s: abs(f(20)[2] - 1.5) < 1e-14,
            'H(5)≈2.28': lambda f, s: abs(f(20)[5] - 2.283333333333333) < 1e-10,
            'increment': lambda f, s: all(
                abs((f(20)[n] - f(20)[n - 1]) - 1.0 / n) < 1e-14
                for n in range(2, 21)
            ),
            'monotone': lambda f, s: all(
                f(20)[n] > f(20)[n - 1] for n in range(2, 21)
            ),
        },
    )

    h.register(
        'mu_convolution_H', mu_convolution_H, args=(20,),
        invariants={
            'F(1)=1':     lambda f, s: abs(f(20)[0][1] - 1.0) < 1e-14,
            'F(2)=0.5':   lambda f, s: abs(f(20)[0][2] - 0.5) < 1e-14,
            'F(3)≈0.833': lambda f, s: abs(f(20)[0][3] - (1.5 + 1 / 3 - 1)) < 1e-10,
            'len':        lambda f, s: len(f(20)[0]) == 21,
        },
    )

    h.register(
        'A_of_n', A_of_n, args=(4,),
        invariants={
            'zero_at_0': lambda f, s: abs(f(0)) < 1e-14,
            'even':      lambda f, s: abs(f(4) - f(-4)) < 1e-14,
            'bounded':   lambda f, s: abs(f(10)) < 30.0,
        },
    )

    h.register(
        'finite_step_central', finite_step_central, args=(4,),
        invariants={
            'π_recovery': lambda f, s: abs(f(4) - math.pi) < 5e-3,
            'n1_zero':    lambda f, s: f(1) == 0.0,
            'n0_zero':    lambda f, s: f(0) == 0.0,
        },
    )

    h.register(
        'bloch_yb_zb', bloch_yb_zb, args=(1.0, 0.5),
        invariants={
            'unit_circle': lambda f, s: all(
                abs(f(a, b)[0] ** 2 + f(a, b)[1] ** 2 - 1.0) < 1e-12
                for a, b in [(1, 0), (0, 1), (3, 4), (1, 1), (-1, 2)]
            ),
            'north_b0': lambda f, s: abs(f(1.0, 0.0)[1] - 1.0) < 1e-12,
            'south_a0': lambda f, s: abs(f(0.0, 1.0)[1] + 1.0) < 1e-12,
            'zero_ab':  lambda f, s: f(0.0, 0.0) == (0.0, 1.0),
        },
    )

    h.register(
        'p_complex', p_complex, args=(2.0,),
        invariants={
            'zero_at_0':  lambda f, s: f(0.0) == 0j,
            'zero_neg':   lambda f, s: f(-1.0) == 0j,
            'modulus':    lambda f, s: abs(abs(f(2.0)) - 0.5) < 1e-12,
        },
    )

    h.register(
        'generate_shocks', generate_shocks,
        args=(mobius_sieve(10), 10, 1e-3, 0.1, 0.5),
        invariants={
            'unit_std_K10': lambda f, s: abs(
                np.std(f(mobius_sieve(10), 10, 1e-3, 0.1, 0.5)) - 1.0
            ) < 0.01,
            # ↓ documented asymmetric bug — should FAIL at K=1
            'unit_std_K1':  lambda f, s: abs(
                np.std(f(mobius_sieve(1), 1, 1e-3, 0.1, 0.5)) - 1.0
            ) < 0.01,
        },
        known_bugs={'unit_std_K1'},
    )

    # ---- Transcendental function ----
    h.register(
        'simulate_mc', simulate_mc, args=(),
        invariants={
            'finite':      lambda f, s: bool(np.all(np.isfinite(f(seed=s)))),
            'positive':    lambda f, s: bool(np.all(f(seed=s) > 0)),
            'reproducible': lambda f, s: bool(
                np.array_equal(f(seed=42), f(seed=42))
            ),
            'different_seeds': lambda f, s: not bool(
                np.array_equal(f(seed=1), f(seed=2))
            ),
        },
    )

    # ---- Run functional tests ----
    h.run()

    # ---- Mutation testing ----
    h.mutation_test('mobius_sieve', {
        'off_by_one': mut_off_by_one,
        'wrong_length': mut_wrong_length,
    })

    h.mutation_test('harmonic_numbers', {
        'off_by_one': mut_off_by_one,
        'wrong_length': mut_wrong_length,
    })

    h.mutation_test('finite_step_central', {
        'swap_sign': mut_swap_sign,
    })

    h.mutation_test('bloch_yb_zb', {
        'swap_sign': mut_swap_sign,
    })

    h.mutation_test('p_complex', {
        'swap_sign': mut_swap_sign,
    })

    h.mutation_test('simulate_mc', {
        'ignore_seed': mut_ignore_seed,
    }, n_seeds=10)

    # ---- Report ----
    h.report()


if __name__ == "__main__":
    demo()