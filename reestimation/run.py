"""Dependence between five frontier stock markets and the S&P 500, January 2014 - March 2024.

Usage: python run.py [--data ../data/daily_indices_2014_2024.csv] [--out results] [--jobs 2]

Two steps: (1) AR-GJR-GARCH filter for each index, order and error distribution chosen by AIC;
(2) bivariate copulas fitted by maximum likelihood to the ranks of the standardised residuals.
The rank-based estimator does not depend on the filter asymptotically (Chen and Fan, 2006; Remillard, 2017),
so bootstrap samples are drawn from pairs of residuals.
"""
from __future__ import annotations

import os
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyvinecopulib as pv
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller

US, MARKETS = "SP500", ["VNI", "MERVAL", "CROBEX", "MASI", "MSM30"]
PERIODS = {"pre": ("2014-01-01", "2019-12-31"), "covid": ("2020-01-01", "2021-12-31"), "post": ("2022-01-01", "2024-12-31")}
F = pv.BicopFamily
FAMILIES = {"Gaussian": (F.gaussian, 0), "Student-t": (F.student, 0), "Clayton": (F.clayton, 0), "Rot-Clayton": (F.clayton, 180), "Gumbel": (F.gumbel, 0),
            "Rot-Gumbel": (F.gumbel, 180), "Frank": (F.frank, 0), "Joe": (F.joe, 0), "Rot-Joe": (F.joe, 180), "BB1": (F.bb1, 0), "Rot-BB1": (F.bb1, 180),
            "BB6": (F.bb6, 0), "Rot-BB6": (F.bb6, 180), "BB7": (F.bb7, 0), "Rot-BB7": (F.bb7, 180), "BB8": (F.bb8, 0), "Rot-BB8": (F.bb8, 180)}
CTRL = pv.FitControlsBicop(num_threads=1)
B_CI, B_TEST, B_GOF, SEED = 1000, 2000, 300, 2024
REFIT = 50            # sessions between re-estimations out of sample


# ---------------------------------------------------------------- data and marginal models
def load(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. The price data are not distributed: see data/README.md")
    p = pd.read_csv(path, parse_dates=["date"]).set_index("date")[[US] + MARKETS]
    if not p.index.is_monotonic_increasing or p.index.has_duplicates:
        raise ValueError("dates must be unique and increasing")
    if p.isna().any().any() or (p <= 0).any().any():
        raise ValueError("index levels must be positive and complete")
    return p


def fit_marginal(y: pd.Series, spec: tuple, **kw):
    lag, p, q, dist = spec
    m = arch_model(y, mean="AR" if lag else "Constant", lags=lag or None, vol="GARCH", p=p, o=1, q=q, dist=dist, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m, m.fit(disp="off")


def select_marginal(y: pd.Series) -> tuple:
    best = None
    for lag in range(6):
        for p, q in ((1, 1), (2, 1), (1, 2)):
            for dist in ("normal", "t", "skewt", "ged"):
                _, f = fit_marginal(y, (lag, p, q, dist), hold_back=5)
                if f.convergence_flag == 0 and (best is None or f.aic < best[0]):
                    best = (f.aic, (lag, p, q, dist), f)
    return best


def ranks(z: np.ndarray) -> np.ndarray:
    """Pseudo-observations rank / (n + 1), column by column."""
    return np.asfortranarray(np.apply_along_axis(stats.rankdata, 0, z) / (len(z) + 1))


# ---------------------------------------------------------------- copulas
def fit(name: str, u: np.ndarray) -> pv.Bicop:
    fam, rot = FAMILIES[name]
    c = pv.Bicop(fam, rot); c.fit(u, CTRL)
    return c


def tails(name: str, c: pv.Bicop) -> tuple[float, float]:
    """Lower and upper tail-dependence coefficients."""
    th = c.parameters.ravel(); base = name.replace("Rot-", "")
    if base == "Student-t":
        r, nu = th; lo = up = 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
    elif base == "Clayton":
        lo, up = (2 ** (-1 / th[0]) if th[0] > 1e-6 else 0.0), 0.0
    elif base in ("Gumbel", "Joe"):
        lo, up = 0.0, 2 - 2 ** (1 / th[0])
    elif base == "BB1":
        lo, up = 2 ** (-1 / (th[0] * th[1])) if th[0] > 1e-6 else 0.0, 2 - 2 ** (1 / th[1])
    elif base == "BB6":
        lo, up = 0.0, 2 - 2 ** (1 / (th[0] * th[1]))
    elif base == "BB7":
        lo, up = 2 ** (-1 / th[1]) if th[1] > 1e-6 else 0.0, 2 - 2 ** (1 / th[0])
    elif base == "BB8":
        lo, up = 0.0, (2 - 2 ** (1 / th[0]) if th[1] > 0.9999 else 0.0)
    else:
        lo = up = 0.0
    return (up, lo) if name.startswith("Rot-") else (lo, up)


def table(u: np.ndarray) -> dict:
    o = {}
    for k in FAMILIES:
        c = fit(k, u); lo, up = tails(k, c)
        o[k] = {"par": c.parameters.ravel().tolist(), "lower": lo, "upper": up, "tau": c.tau, "loglik": c.loglik(u), "aic": c.aic(u)}
    return o


def symmetry_test(u: np.ndarray, rng) -> dict:
    """Radial symmetry: Cramer-von Mises distance between the empirical copula and its survival copula on a 20 x 20 grid.

    Under H0 a pair (u, v) can be replaced by (1 - u, 1 - v); the p-value reflects random subsets and re-ranks them.
    """
    e = np.linspace(0, 1, 21)

    def stat(x):
        c = lambda w: np.histogram2d(w[:, 0], w[:, 1], bins=(e, e))[0].cumsum(0).cumsum(1) / len(w)
        return ((c(x) - c(1 - x)) ** 2).sum()

    s = stat(u); b = np.empty(B_TEST)
    for i in range(B_TEST):
        m = rng.random(len(u)) < .5; b[i] = stat(ranks(np.where(m[:, None], 1 - u, u) + 1e-9 * rng.standard_normal(u.shape)))
    return {"stat": s, "p": (1 + (b >= s).sum()) / (B_TEST + 1)}


def rosenblatt_stat(c: pv.Bicop, u: np.ndarray) -> float:
    """S_n(B) of Genest, Remillard and Beaudoin (2009)."""
    e = np.column_stack([u[:, 0], c.hfunc1(u)]); n = len(e); a = 1 - e
    m = (np.minimum(a[:, None, 0], a[None, :, 0]) * np.minimum(a[:, None, 1], a[None, :, 1])).sum()
    return n / 9 - 0.5 * ((1 - e ** 2).prod(axis=1)).sum() + m / n


def gof(name: str, u: np.ndarray, seed: int) -> dict:
    c = fit(name, u); s = rosenblatt_stat(c, u); hit = 0
    for b in range(B_GOF):
        v = ranks(c.sample(len(u), seeds=[seed, b + 1])); hit += rosenblatt_stat(fit(name, v), v) >= s
    return {"stat": s, "p": (1 + hit) / (B_GOF + 1)}


def bootstrap(z: np.ndarray, seed: int) -> np.ndarray:
    """Pairs bootstrap: tau, rho, nu, lambda of Student-t, lower and upper lambda of Rot-BB7, difference."""
    rng = np.random.default_rng(seed); o = np.empty((B_CI, 7)); n = len(z)
    for b in range(B_CI):
        x = z[rng.integers(0, n, n)]; u = ranks(x + 1e-9 * rng.standard_normal(x.shape))
        t, s = fit("Student-t", u), fit("Rot-BB7", u); lo, up = tails("Rot-BB7", s); r, nu = t.parameters.ravel()
        o[b] = stats.kendalltau(u[:, 0], u[:, 1])[0], r, nu, tails("Student-t", t)[0], lo, up, lo - up
    return o


def stability(groups: list, seed: int) -> dict:
    """H0: one Student-t copula in all periods. Permutation of period labels; statistics: log-likelihood ratio and max-min of tau."""
    rng = np.random.default_rng(seed); z = np.vstack(groups); cut = np.cumsum([len(g) for g in groups])[:-1]

    def stat(parts):
        us = [ranks(g) for g in parts]; pooled = np.asfortranarray(np.vstack(us))
        return sum(fit("Student-t", u).loglik(u) for u in us) - fit("Student-t", pooled).loglik(pooled), np.ptp([stats.kendalltau(*u.T)[0] for u in us])

    s = np.array(stat(groups)); b = np.array([stat(np.split(z[rng.permutation(len(z))], cut)) for _ in range(500)])
    return {"lr": 2 * s[0], "p_lr": (1 + (b[:, 0] >= s[0]).sum()) / 501, "tau_range": s[1], "p_tau": (1 + (b[:, 1] >= s[1]).sum()) / 501}


def joint_tail(u: np.ndarray, fits: dict, q: float = 0.05) -> dict:
    n = len(u); at = np.asfortranarray([[q, q], [1 - q, 1 - q]])
    o = {"n": n, "low": int(((u <= q).all(1)).sum()), "high": int(((u >= 1 - q).all(1)).sum()), "independent": n * q * q}
    for k in fits:
        c = fits[k]; o[k] = {"low": n * c.cdf(at[:1])[0], "high": n * (1 - 2 * (1 - q) + c.cdf(at[1:])[0])}
    p = np.array([o["low"], o["high"]]) / n; o["ratio"] = p[0] / q / q; o["p_low_vs_indep"] = stats.binomtest(o["low"], n, q * q, alternative="greater").pvalue
    o["p_low_high"] = stats.binomtest(o["low"], o["low"] + o["high"], .5).pvalue
    return o


# ---------------------------------------------------------------- out-of-sample copula forecasts
def oos_pit(r: pd.DataFrame, specs: dict, start: int) -> np.ndarray:
    """One-step-ahead probability transforms: filter parameters and residual ECDF use only data before each block."""
    n = len(r); U = np.full((n, r.shape[1]), np.nan)
    train = {}
    for a in range(start, n, REFIT):
        b = min(a + REFIT, n); cols = []
        for j, k in enumerate(r):
            _, f = fit_marginal(r[k].iloc[:a], specs[k])
            m = arch_model(r[k].iloc[:b], mean="AR" if specs[k][0] else "Constant", lags=specs[k][0] or None, vol="GARCH", p=specs[k][1], o=1, q=specs[k][2], dist=specs[k][3])
            g = m.fix(f.params); z = (g.resid / g.conditional_volatility).to_numpy(); past = np.sort(z[:a][~np.isnan(z[:a])])
            U[a:b, j] = np.clip(np.searchsorted(past, z[a:b], side="right") / (len(past) + 1), .5 / (len(past) + 1), 1 - .5 / (len(past) + 1)); cols.append(z[:a])
        Z = np.column_stack(cols); train[a] = Z[~np.isnan(Z).any(1)]
    return U, train


def dm(d: np.ndarray) -> dict:
    n = len(d); t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    return {"mean": d.mean(), "t": t, "p": 2 * stats.t.sf(abs(t), n - 1)}


# ---------------------------------------------------------------- work units
def job(a):
    kind, key, x = a[0], a[1], a[2:]
    if kind == "gof": return kind, key, gof(x[0], x[1], x[2])
    if kind == "boot": return kind, key, bootstrap(*x)
    return kind, key, stability(*x)


def main(data: str, out: str, jobs: int) -> None:
    p = load(data); r = (100 * np.log(p).diff()).dropna(); gap = p.index.to_series().diff().dt.days.dropna(); rng = np.random.default_rng(SEED)
    per = {k: (r.index >= a) & (r.index <= b) for k, (a, b) in PERIODS.items()}; per_all = {"all": np.ones(len(r), bool)} | per
    res = {"data": {"dates": len(p), "returns": len(r), "first": str(p.index[0].date()), "last": str(p.index[-1].date()), "mean_gap": gap.mean(), "one_day": (gap == 1).mean(),
                    "n": {k: int(v.sum()) for k, v in per_all.items()}, "growth": (100 * (p.iloc[-1] / p.iloc[0] - 1)).to_dict()}}
    res["desc"] = {g: {k: {"mean": x.mean(), "sd": x.std(ddof=1), "min": x.min(), "max": x.max(), "skew": stats.skew(x, bias=False), "exkurt": stats.kurtosis(x, bias=False)}
                       for k in r for x in [r[k][m]]} for g, m in per_all.items()}
    res["tests"] = {k: {"jb_p": stats.jarque_bera(r[k]).pvalue, "arch_p": het_arch(r[k] - r[k].mean(), nlags=5, result_object=False)[1],
                        "adf_p": adfuller(r[k], result_object=False)[1]} for k in r}
    res["pearson"] = {g: r[m].corr()[US].to_dict() for g, m in per_all.items()}
    shock = (r.index >= "2020-02-24") & (r.index <= "2020-03-20")          # COVID-19 period without the 14 crash sessions
    res["pearson"]["covid_without_crash"] = r[per["covid"] & ~shock].corr()[US].to_dict()

    Z, specs, res["marginal"] = {}, {}, {}
    for k in r:
        aic, spec, f = select_marginal(r[k]); specs[k] = spec; z = (f.resid / f.conditional_volatility); Z[k] = z; x = z.dropna(); d = f.model.distribution
        th = f.params[-d.num_params:] if d.num_params else None; pit = d.cdf(x.to_numpy(), th)
        res["marginal"][k] = {"spec": list(spec), "aic": aic, "params": f.params.to_dict(), "p": f.pvalues.to_dict(), "lb_p": acorr_ljungbox(x, [10]).lb_pvalue.iloc[0],
                              "lb_abs_p": acorr_ljungbox(x.abs(), [10]).lb_pvalue.iloc[0], "ks_p": stats.kstest(pit, "uniform").pvalue, "cvm_p": stats.cramervonmises(pit, "uniform").pvalue}
    Z = pd.DataFrame(Z); ok = Z.notna().all(axis=1); Z = Z[ok]; per_z = {k: v[ok.to_numpy()] for k, v in per_all.items()}; res["n_resid"] = {k: int(v.sum()) for k, v in per_z.items()}

    # copula tables, symmetry, joint tails, lagged dependence
    res["kendall"] = {k: {g: stats.kendalltau(Z[US][m], Z[k][m])[0] for g, m in per_z.items()} for k in MARKETS}
    res["copula"], res["symmetry"], res["joint"], res["lag"], res["stress"], tasks = {}, {}, {}, {}, {}, []
    for i, k in enumerate(MARKETS):
        z = Z[[US, k]].to_numpy(); res["copula"][k], res["symmetry"][k], res["joint"][k] = {}, {}, {}
        for g, m in per_z.items():
            u = ranks(z[m]); res["copula"][k][g] = table(u); res["symmetry"][k][g] = symmetry_test(u, rng)
            res["joint"][k][g] = joint_tail(u, {q: fit(q, u) for q in ("Gaussian", "Student-t", "Rot-BB7")})
            tasks.append(("boot", (k, g), z[m], SEED + i))
            if g == "all": tasks += [("gof", (k, q), q, u, SEED + i) for q in ("Gaussian", "Student-t", "Rot-Gumbel", "Rot-BB7")]
        tasks.append(("stab", k, [z[per_z[g]] for g in PERIODS], SEED + i))
        lz = np.column_stack([Z[US].shift(1), Z[k]])[1:]; lu = ranks(lz); lt = fit("Student-t", lu); lagt = table(lu)
        res["lag"][k] = {"tau": stats.kendalltau(*lu.T)[0], "p": stats.kendalltau(*lu.T)[1], "best": min(lagt, key=lambda q: lagt[q]["aic"]), "lambda_t": tails("Student-t", lt)[0],
                         "tau_same": stats.kendalltau(z[:, 0], z[:, 1])[0], "horizon": {h: stats.kendalltau(*(np.add.reduceat(r[[US, k]].to_numpy()[: len(r) // h * h], np.arange(0, len(r) // h * h, h))).T)[0] for h in (1, 2, 3, 5, 10)}}
        q = r[US] <= r[US].quantile(.05); up = r[US] >= r[US].quantile(.95)
        res["stress"][k] = {"mean_worst": r[k][q].mean(), "mean_best": r[k][up].mean(), "mean_other": r[k][~q & ~up].mean(), "share_down": (r[k][q] < 0).mean(), "n": int(q.sum()),
                            "in_sd_worst": r[k][q].mean() / r[k].std(), "in_sd_best": r[k][up].mean() / r[k].std()}
    res["stress"][US] = {"mean_worst": r[US][q].mean(), "mean_best": r[US][up].mean(), "threshold": r[US].quantile(.05)}

    with ProcessPoolExecutor(jobs) as ex:
        done = list(ex.map(job, tasks))
    ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist(); res["gof"], res["ci"], res["stability"], boots = {k: {} for k in MARKETS}, {k: {} for k in MARKETS}, {}, {}
    for kind, key, v in done:
        if kind == "gof": res["gof"][key[0]][key[1]] = v
        elif kind == "boot":
            boots[key] = v; res["ci"][key[0]][key[1]] = {n: ci(v[:, j]) for j, n in enumerate(("tau", "rho", "nu", "lambda_t", "lower_bb7", "upper_bb7", "diff_bb7"))}
        else: res["stability"][key] = v
    # change of tau and lambda between periods, independent bootstraps
    prng = np.random.default_rng(SEED); res["change"] = {}
    for k in MARKETS:
        res["change"][k] = {}
        for a, b in (("pre", "covid"), ("covid", "post"), ("pre", "post")):
            x, y = boots[k, a], boots[k, b][prng.permutation(B_CI)]
            res["change"][k][f"{a}-{b}"] = {"tau": ci(y[:, 0] - x[:, 0]), "lambda_t": ci(y[:, 3] - x[:, 3]), "lower_bb7": ci(y[:, 4] - x[:, 4])}

    # out of sample: specification chosen on 2014-2019, expanding window
    start = int(per["pre"].sum()); s0 = {k: select_marginal(r[k].iloc[:start])[1] for k in r}; U, train = oos_pit(r, s0, start); res["oos"] = {"start": str(r.index[start].date()), "n": len(r) - start}
    names = ("Gaussian", "Student-t", "Rot-BB7", "Rot-Gumbel", "Frank")
    for j, k in enumerate(MARKETS, 1):
        ls = {q: np.empty(len(r) - start) for q in names}
        for a, z in train.items():
            b = min(a + REFIT, len(r)); u = ranks(z[:, [0, j]]); x = np.asfortranarray(U[a:b][:, [0, j]])
            for q in names: ls[q][a - start:b - start] = np.log(np.maximum(fit(q, u).pdf(x), 1e-12))
        res["oos"][k] = {q: {"score": v.mean(), "vs_indep": dm(v), "vs_gauss": dm(v - ls["Gaussian"]) if q != "Gaussian" else None} for q, v in ls.items()}
        res["oos"][k]["t_minus_bb7"] = dm(ls["Student-t"] - ls["Rot-BB7"])

    def conv(o):
        if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)): return [conv(v) for v in o]
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, np.integer): return int(o)
        return float(f"{float(o):.6g}") if isinstance(o, (float, np.floating)) else o

    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "results.json").write_text(json.dumps(conv(res), indent=1), encoding="utf-8")
    Z.round(5).to_csv(Path(out, "standardised_residuals.csv"))
    print("written", Path(out, "results.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/daily_indices_2014_2024.csv"); ap.add_argument("--out", default="results"); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args(); main(a.data, a.out, a.jobs)
