"""Split-panel jackknife for the application: TSNB-NAR fitted to each half of the sample.
Writes output/app_spj.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from snbnar import NetCountAR
import design

OUT = os.path.join(design.ROOT, "output")
d, states, A, W = design.load()
X, xn = design.design(d)
Y = d.values.astype(float)
T = Y.shape[0] - 1; h = T // 2
full = json.load(open(os.path.join(OUT, "app_results.json")))["full"]["SNBNAR"]["coef"]
KEEP = ("b1_own", "b2_net", "b3_feed", "g_rain", "g_elec")
res = {"half_rows": [[0, h], [h, T]], "months": [d.index[0], d.index[h], d.index[T]]}
halves = []
for rows in (slice(0, h + 1), slice(h, T + 1)):
    m = NetCountAR(Y[rows], W, X[rows], model="softplus", xnames=xn).fit()
    halves.append({k: [float(m.coef(k)[0]), float(m.coef(k)[1])] for k in KEEP})
res["half1"], res["half2"] = halves
res["spj"] = {k: 2 * full[k][0] - 0.5 * (halves[0][k][0] + halves[1][k][0]) for k in KEEP}
res["spj_persistence"] = sum(abs(res["spj"][k]) for k in ("b1_own", "b2_net", "b3_feed"))
json.dump(res, open(os.path.join(OUT, "app_spj.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
