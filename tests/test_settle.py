"""Pure-stdlib unit tests for looper.evalsettle (incomplete gamma + right-censored MLE/BIC recovery).
Runs with zero torch/scipy dependencies (safe on xandros or any CPU host)."""
import importlib.util
import math
import os
import random

_SPEC = importlib.util.spec_from_file_location(
    "evalsettle",
    os.path.join(os.path.dirname(__file__), "..", "looper", "evalsettle.py"),
)
S = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(S)


def test_gammainc_known_values():
    # For integer k=1: P(1, x) = 1 - exp(-x)
    for x in (0.1, 0.5, 1.0, 2.5, 6.0):
        got = S._gammainc_p(1.0, x)
        want = 1.0 - math.exp(-x)
        assert abs(got - want) < 1e-11, f"k=1, x={x}: {got} != {want}"
    # For integer k=2: P(2, x) = 1 - (1 + x) exp(-x)
    for x in (0.2, 1.0, 3.0, 7.0):
        got = S._gammainc_p(2.0, x)
        want = 1.0 - (1.0 + x) * math.exp(-x)
        assert abs(got - want) < 1e-11, f"k=2, x={x}: {got} != {want}"
    # For half-integer k=0.5: P(0.5, x) = erf(sqrt(x))
    for x in (0.25, 1.0, 2.0, 4.0):
        got = S._gammainc_p(0.5, x)
        want = math.erf(math.sqrt(x))
        assert abs(got - want) < 1e-11, f"k=0.5, x={x}: {got} != {want}"


def _sample_counts(ps, n, seed):
    rng = random.Random(seed)
    cdfs = []
    acc = 0.0
    for p in ps:
        acc += p
        cdfs.append(acc)
    counts = [0] * len(ps)
    for _ in range(n):
        u = rng.random()
        for i, c in enumerate(cdfs):
            if u <= c:
                counts[i] += 1
                break
    return counts


def test_mle_bic_recovery():
    M = 6  # 7 bins: T=1..6 and T>=7 (right-censored)
    N = 20000

    # 1. Pure Geometric(p=0.55) -> BIC must prefer 1-param geometric
    c_geo = _sample_counts(S.pmf_geometric(M, 0.55), N, seed=1)
    r_geo = S.fit_settling_models(c_geo, offset=1)
    assert r_geo["best_by_bic"] == "geometric", f"expected geometric, got {r_geo['best_by_bic']}"
    p_hat = next(f for f in r_geo["fits"] if f["model"] == "geometric")["params"]["p"]
    assert abs(p_hat - 0.55) < 0.02, f"p_hat={p_hat}"

    # 2. Pure Shifted Poisson(lam=1.8) -> BIC must prefer 1-param shifted_poisson
    c_poi = _sample_counts(S.pmf_poisson(M, 1.8), N, seed=2)
    r_poi = S.fit_settling_models(c_poi, offset=1)
    assert r_poi["best_by_bic"] == "shifted_poisson", f"expected shifted_poisson, got {r_poi['best_by_bic']}"
    lam_hat = next(f for f in r_poi["fits"] if f["model"] == "shifted_poisson")["params"]["lam"]
    assert abs(lam_hat - 1.8) < 0.05, f"lam_hat={lam_hat}"

    # 3. Overdispersed Negative Binomial(r=0.8, p=0.35) -> 2-param overdispersed wins decisively over 1-param
    c_nb = _sample_counts(S.pmf_negbin(M, 0.8, 0.35), N, seed=3)
    r_nb = S.fit_settling_models(c_nb, offset=1)
    assert r_nb["best_by_bic"] in ("neg_binomial", "discretized_gamma"), f"got {r_nb['best_by_bic']}"
    assert r_nb["dispersion_Y"] > 1.2

    # 4. Multi-stage Discretized Gamma(k=3.0, theta=0.8) -> interior mode, rising hazard, beats Geometric decisively
    c_gam = _sample_counts(S.pmf_disc_gamma(M, 3.0, 0.8), N, seed=4)
    r_gam = S.fit_settling_models(c_gam, offset=1)
    assert r_gam["best_by_bic"] == "discretized_gamma", f"expected discretized_gamma, got {r_gam['best_by_bic']}"
    gam_fit = next(f for f in r_gam["fits"] if f["model"] == "discretized_gamma")
    assert abs(gam_fit["params"]["k"] - 3.0) < 0.25, f"k_hat={gam_fit['params']}"
    assert abs(gam_fit["params"]["theta"] - 0.8) < 0.12, f"th_hat={gam_fit['params']}"
    # Verify empirical hazard rises over the first 3 bins (IFR signature of k > 1 Gamma)
    assert r_gam["emp_hazards"][0] < r_gam["emp_hazards"][1] < r_gam["emp_hazards"][2], r_gam["emp_hazards"]


if __name__ == "__main__":
    test_gammainc_known_values()
    test_mle_bic_recovery()
    print("ALL EVALSETTLE TESTS PASS")
