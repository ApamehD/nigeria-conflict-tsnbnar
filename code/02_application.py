"""Application: monthly ACLED political-violence events in Nigeria's 36 states and the FCT,
February 2018 to November 2026 (January 2018 is the presample month).

Writes output/app_results.json and output/app_arrays.npz. Run from the code folder:
    python 02_application.py
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from snbnar import NetCountAR, nb_logpmf, nb_cdf, rps, pit_hist, softplus, dsoftplus
import design

OUT = os.path.join(design.ROOT, "output")
os.makedirs(OUT, exist_ok=True)
H = 12                                            # hold-out months

d, states, A, W = design.load()
Y = d.values.astype(float)
T1, N = Y.shape
months = list(d.index)

def X_of(trend="state", elections=True):
    return design.design(d, trend=trend, elections=elections)

MODELS = {   # key: (label, link, terms, trend)
    "SNBNAR":  ("TSNB-NAR",                   "softplus",  ("own", "net", "feed"), "state"),
    "SNBAR":   ("TSNB-NAR without network",       "softplus",  ("own", "feed"),        "state"),
    "SNBNARx": ("TSNB-NAR without feedback",     "softplus",  ("own", "net"),         "state"),
    "SNBNARc": ("TSNB-NAR with common trend",    "softplus",  ("own", "net", "feed"), "common"),
    "LNAR":    ("Log-linear NAR",             "loglinear", ("own", "net", "feed"), "state"),
    "NBGLM":   ("NB regression (static)",     "loglinear", (),                     "state"),
}


def build(key, Ysub=None, Xsub=None, c=1.0):
    lab, link, terms, trend = MODELS[key]
    X, xn = X_of(trend)
    Ys = Y if Ysub is None else Ysub
    Xs = X if Xsub is None else Xsub
    return NetCountAR(Ys, W, Xs, model=link, terms=terms, c=c, xnames=xn), X


def summary(m):
    out = {"T": int(m.T1 - 1), "p": int(m.p), "qll": m.qll, "nbll": m.nbll, "aic": m.aic, "bic": m.bic,
           "phi": m.phi, "persistence": m.persistence(), "converged": bool(m.opt.success),
           "coef": {nm: [float(m.theta[k]), float(m.se[k])] for k, nm in enumerate(m.names)}}
    return out


res = {"states": states, "months": months, "n_edges": int(A.sum() / 2),
       "degree": A.sum(1).astype(int).tolist(), "H": H, "models": {k: v[0] for k, v in MODELS.items()}}

# ------------------------------------------------------------------ 1. full-sample fits
t0 = time.time()
full = {}
for key in MODELS:
    m, _ = build(key)
    m.fit()
    full[key] = m
    res.setdefault("full", {})[key] = summary(m)
    print(f"{key:8s} AIC {m.aic:9.1f}  BIC {m.bic:9.1f}  pers {m.persistence():.3f}  phi {m.phi:.2f}  conv {m.opt.success}", flush=True)
print(f"full-sample fits {time.time()-t0:.0f}s", flush=True)

# Wald tests on the main model
m1 = full["SNBNAR"]
for nm in ("b1_own", "b2_net", "b3_feed", "g_rain", "g_elec"):
    est, se = m1.coef(nm)
    res.setdefault("wald", {})[nm] = {"z": est / se, "p": 2 * stats.norm.sf(abs(est / se))}
# state trend slopes: sign and significance at 5%
slopes = {s: m1.coef(f"d[{s}]") for s in states}
res["trend_slopes"] = {s: [float(a), float(b)] for s, (a, b) in slopes.items()}
res["n_trend_up"] = int(sum(a / b > 1.96 for a, b in slopes.values()))
res["n_trend_down"] = int(sum(a / b < -1.96 for a, b in slopes.values()))
# joint Wald test that all state slopes are equal (37-1 restrictions)
idx = [m1.names.index(f"d[{s}]") for s in states]
Rm = np.zeros((N - 1, m1.p))
for r in range(N - 1):
    Rm[r, idx[r]] = 1.0; Rm[r, idx[r + 1]] = -1.0
rv = Rm @ m1.theta
wstat = float(rv @ np.linalg.solve(Rm @ m1.cov @ Rm.T, rv))
res["wald_equal_slopes"] = {"stat": wstat, "df": N - 1, "p": float(stats.chi2.sf(wstat, N - 1))}

# where on the softplus curve the fitted linear predictor sits: s'(eta) = expit(eta/c)
lam1 = m1.lam
lmx = np.maximum(lam1, 1e-12)
eta1 = lmx + np.log(-np.expm1(-lmx))                       # inverse softplus, c = 1
slope = 1 / (1 + np.exp(-eta1))
res["share_eta_negative"] = float(np.mean(eta1 < 0))
res["mean_link_slope"] = float(slope.mean())
res["link_slope_q"] = np.quantile(slope, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()

# in-sample PIT and scores
pits = {}
for key in ("SNBNAR", "LNAR", "NBGLM"):
    m = full[key]
    y = m.Y[1:]
    pits[key] = pit_hist(y, m.lam, m.phi).tolist()
    res.setdefault("insample_scores", {})[key] = {
        "logs": float(-nb_logpmf(y, m.lam, m.phi).mean()),
        "rps": float(rps(y, m.lam, m.phi).mean()),
        "pearson_disp": float(np.sum((y - m.lam) ** 2 / (m.lam * (1 + m.lam / m.phi))) / (y.size - m.p)),
    }
res["pit_insample"] = pits
# Pearson residual autocorrelation (lag 1, averaged over states) for the main model
pr = (m1.Y[1:] - lam1) / np.sqrt(lam1 * (1 + lam1 / m1.phi))
acf1 = [np.corrcoef(pr[1:, i], pr[:-1, i])[0, 1] for i in range(N)]
res["pearson_acf1_mean"] = float(np.nanmean(acf1))
res["pearson_acf1_range"] = [float(np.nanmin(acf1)), float(np.nanmax(acf1))]
# Moran's I of Pearson residuals each month, averaged
def moran(z, Wm):
    z = z - z.mean()
    return (len(z) / Wm.sum()) * (z @ Wm @ z) / (z @ z)
mi = [moran(pr[t], A) for t in range(pr.shape[0])]
res["moran_resid_mean"] = float(np.mean(mi))
res["moran_resid_share_sig"] = None      # filled below by permutation
rng = np.random.default_rng(2026)
sig = 0
for t in range(pr.shape[0]):
    perm = np.array([moran(rng.permutation(pr[t]), A) for _ in range(499)])
    sig += (np.mean(perm >= mi[t]) < 0.05)
res["moran_resid_share_sig"] = sig / pr.shape[0]
mi_y = [moran(np.log1p(Y[t]), A) for t in range(1, T1)]
res["moran_logy_mean"] = float(np.mean(mi_y))

# ------------------------------------------------------------------ 2. sensitivity to c
sens = {}
for c in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    m, _ = build("SNBNAR", c=c)
    m.fit(start=m1.theta, multistart=False)
    sens[str(c)] = {"qll": m.qll, "nbll": m.nbll, "aic": m.aic, "phi": m.phi,
                    "persistence": m.persistence(), "b1": m.coef("b1_own"), "b2": m.coef("b2_net"), "b3": m.coef("b3_feed")}
    print(f"c={c}: AIC {m.aic:.1f} pers {m.persistence():.3f} b2 {m.coef('b2_net')[0]:.3f}", flush=True)
res["c_sensitivity"] = sens

# ------------------------------------------------------------------ 3. expanding-window one-step forecasts
Ttr = T1 - 1 - H                                   # last training row for the first forecast
fc = {k: {"mu": np.zeros((H, N)), "phi": np.zeros(H)} for k in MODELS}
prev = {}
t0 = time.time()
for h in range(H):
    last = Ttr + h                                 # rows 0..last used for estimation
    for key in MODELS:
        Xk = X_of(MODELS[key][3])[0]
        m, _ = build(key, Ysub=Y[: last + 1], Xsub=Xk[: last + 1])
        m.fit(start=prev.get(key), multistart=(h == 0))
        prev[key] = m.theta
        lam = m.onestep(Y[: last + 2], Xk[: last + 2])
        fc[key]["mu"][h] = lam[-1]
        fc[key]["phi"][h] = m.phi
    print(f"origin {months[last]} done ({time.time()-t0:.0f}s)", flush=True)

yh = Y[Ttr + 1:]                                   # (H, N) hold-out counts
scores, monthly_logs = {}, {}
for key in MODELS:
    mu = fc[key]["mu"]
    ls = np.array([-nb_logpmf(yh[h], mu[h], fc[key]["phi"][h]) for h in range(H)])
    rp = np.array([rps(yh[h], mu[h], fc[key]["phi"][h]) for h in range(H)])
    lo = np.array([np.array(stats.nbinom.ppf(0.05, fc[key]["phi"][h], fc[key]["phi"][h] / (fc[key]["phi"][h] + mu[h]))) for h in range(H)])
    hi = np.array([np.array(stats.nbinom.ppf(0.95, fc[key]["phi"][h], fc[key]["phi"][h] / (fc[key]["phi"][h] + mu[h]))) for h in range(H)])
    cover = np.mean((yh >= lo) & (yh <= hi))
    scores[key] = {"logs": float(ls.mean()), "rps": float(rp.mean()), "mae": float(np.abs(yh - mu).mean()),
                   "rmse": float(np.sqrt(((yh - mu) ** 2).mean())), "cover90": float(cover),
                   "pois_logs": float(-stats.poisson.logpmf(yh, mu).mean())}
    monthly_logs[key] = ls.sum(1)
    fc[key]["lo"], fc[key]["hi"] = lo, hi
# Diebold-Mariano style comparison on monthly summed log scores (one-step: no HAC needed)
dm = {}
for key in MODELS:
    if key == "SNBNAR":
        continue
    dd = monthly_logs[key] - monthly_logs["SNBNAR"]     # > 0 favours SNB-NAR
    tstat = dd.mean() / (dd.std(ddof=1) / np.sqrt(H))
    dm[key] = {"mean_diff": float(dd.mean()), "t": float(tstat), "p_one_sided": float(stats.t.sf(tstat, H - 1)),
               "wins": int(np.sum(dd > 0))}
res["forecast"] = {"origins": months[Ttr: Ttr + H], "targets": months[Ttr + 1:], "scores": scores, "dm": dm,
                   "pit_holdout": {k: pit_hist(yh, fc[k]["mu"], np.mean(fc[k]["phi"])).tolist() for k in ("SNBNAR", "LNAR")}}

# ------------------------------------------------------------------ 4. spillovers: linearised 12-month responses
th = dict(zip(m1.names, m1.theta))
b1, b2, b3 = th["b1_own"], th["b2_net"], th["b3_feed"]
Dlast = dsoftplus(eta1[-1])                        # link slopes in the last sample month
G = Dlast[:, None] * ((b1 + b3) * np.eye(N) + b2 * W)   # response map once Y is replaced by its mean
Dmat = Dlast[:, None] * (b1 * np.eye(N) + b2 * W)        # impact of an observed shock
resp = np.zeros((N, N))                            # resp[i, j]: 12-month cumulative response of i to +1 event in j
dl = Dmat.copy()
for hh in range(12):
    resp += dl
    dl = G @ dl
total = resp.sum(0)
spill = (total - np.diag(resp)) / total
res["spillover"] = {"total_12m": total.tolist(), "share_other_states": spill.tolist(),
                    "own_12m": np.diag(resp).tolist(), "b": [b1, b2, b3]}
# stationary-regime multiplier of the network term alone (link slope 1)
res["long_run_multiplier"] = float(1 / (1 - (b1 + b2 + b3)))

json.dump(res, open(os.path.join(OUT, "app_results.json"), "w"), indent=1, default=float)
np.savez_compressed(os.path.join(OUT, "app_arrays.npz"), Y=Y, A=A, W=W,
                    lam_snbnar=m1.lam, lam_lnar=full["LNAR"].lam, lam_nbglm=full["NBGLM"].lam,
                    phi_snbnar=m1.phi, phi_lnar=full["LNAR"].phi,
                    **{f"fc_{k}_{f}": fc[k][f] for k in MODELS for f in ("mu", "phi", "lo", "hi")},
                    theta_snbnar=m1.theta, names_snbnar=np.array(m1.names), spill_resp=resp)
print("saved", flush=True)
