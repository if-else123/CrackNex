"""Shared interval arithmetic for the paper-2 reports.

One module on purpose: p1_summary.py and p1_verdict.py each used to carry their
own t convention, which produced two different 95% CIs for the same k=1 -> k=10
comparison (2.776 vs the Welch df). Both scripts now import from here.

  paired_ci(diffs)  t(0.975, n-1) on n paired differences. For the 5-episode
                    grid n=5 and t=2.776, the constant paper 1 also uses.
  welch(a, b)       Welch-Satterthwaite df with t interpolated from TTAB.
                    Used whenever the two sides differ in n or in which random
                    draws they average over (k=1 vs k=10, 5 vs 20 draws).
"""
import math

TTAB = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
        20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
        1e9: 1.960}


def tq(df):
    """Two-sided 95% t quantile.

    SciPy is used for the actual df (including Welch--Satterthwaite values).
    The table remains a dependency-free fallback for a missing SciPy install.
    """
    try:
        from scipy.stats import t as student_t
        return float(student_t.ppf(0.975, df))
    except ImportError:
        pass
    keys = sorted(TTAB)
    if df >= keys[-1]:
        return TTAB[keys[-1]]
    for i, k in enumerate(keys):
        if df <= k:
            if i == 0:
                return TTAB[k]
            lo = keys[i - 1]
            return TTAB[lo] + (TTAB[k] - TTAB[lo]) * (df - lo) / (k - lo)
    return TTAB[keys[-1]]


def mean_sd(xs):
    """Return the mean and population SD, retained for descriptive tables."""
    n = len(xs)
    if n < 1:
        raise ValueError('mean_sd requires at least one observation')
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / n)


def sample_sd(xs):
    """Return the unbiased sample SD used for inferential intervals."""
    n = len(xs)
    if n < 2:
        raise ValueError('sample_sd requires at least two observations')
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def paired_ci(diffs):
    """(mean, (lo, hi), df) for paired differences."""
    n = len(diffs)
    m = sum(diffs) / n
    se = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1) / n)
    t = tq(n - 1)
    return m, (m - t * se, m + t * se), n - 1


def welch(a, b):
    """(mean(a)-mean(b), (lo, hi), df) with a sample-SD Welch 95% CI."""
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa, sb = sample_sd(a), sample_sd(b)
    na, nb = len(a), len(b)
    va, vb = sa ** 2 / na, sb ** 2 / nb
    se = math.sqrt(va + vb)
    if se == 0:
        return ma - mb, (ma - mb, ma - mb), float('inf')
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    t = tq(df)
    return ma - mb, (ma - mb - t * se, ma - mb + t * se), df


def t_two_sided_p(t_abs, df):
    """Two-sided Student-t p-value; SciPy is part of the plotting environment."""
    if df == float('inf'):
        return math.erfc(abs(t_abs) / math.sqrt(2.0))
    from scipy.stats import t as student_t
    return float(2.0 * student_t.sf(abs(t_abs), df))


def p_from_ci(effect, ci, df):
    """Recover the two-sided p-value from a symmetric t interval."""
    if not math.isfinite(df):
        return 0.0 if ci[0] > 0 or ci[1] < 0 else 1.0
    half = (ci[1] - ci[0]) / 2.0
    return 1.0 if half == 0 else t_two_sided_p(abs(effect) / half * tq(df), df)


def holm(pvalues):
    """Holm step-down adjusted p-values in the input order."""
    n = len(pvalues)
    order = sorted(range(n), key=lambda i: pvalues[i])
    adjusted = [0.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted
