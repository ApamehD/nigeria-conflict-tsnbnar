"""Sensitivity to the shape of the trends: the TSNB-NAR with state trends that may change slope
at mid-sample (June 2022). Writes output/app_hinge.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from snbnar import NetCountAR
import design

OUT = os.path.join(design.ROOT, "output")
d, states, A, W = design.load()
X, xn = design.design(d)
T1, N = X.shape[0], len(states)
tau = np.arange(T1) / (T1 - 1)
hinge = np.maximum(tau - 0.5, 0)
H = np.zeros((T1, N, N))
for i in range(N):
    H[:, i, i] = hinge
Xh = np.concatenate([X, H], axis=2)
xnh = xn + [f"h[{s}]" for s in states]
m = NetCountAR(d.values.astype(float), W, Xh, model="softplus", xnames=xnh).fit()
idx = [m.names.index(f"h[{s}]") for s in states]
th = m.theta[idx]; C = m.cov[np.ix_(idx, idx)]
wst = float(th @ np.linalg.solve(C, th))
res = {"persistence": m.persistence(), "phi": m.phi, "aic": m.aic, "bic": m.bic, "conv": bool(m.opt.success),
       "coef": {k: [float(v) for v in m.coef(k)] for k in ("b1_own", "b2_net", "b3_feed", "g_rain", "g_elec")},
       "wald_hinge": {"stat": wst, "df": N, "p": float(stats.chi2.sf(wst, N))},
       "n_sig_bend": int(np.sum(np.abs(th / np.sqrt(np.diag(C))) > 1.96))}
json.dump(res, open(os.path.join(OUT, "app_hinge.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
