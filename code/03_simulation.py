"""Monte Carlo study for the SNB-NAR model on the real 37-node network.

Data are generated from the fitted SNB-NAR of the application (state intercepts, state
trends, rainy-season effect, own, network and feedback coefficients, NB dispersion), with
the election dummy left out. Scenario A uses the fitted values; scenario B sets the network
coefficient to zero to study the size of the Wald test. Results go to output/sim_raw.jsonl
(one line per replication) so that an interrupted run can resume.

    python 03_simulation.py [R_A] [R_B]
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from snbnar import NetCountAR
import design

OUT = os.path.join(design.ROOT, "output")
RAW = os.path.join(OUT, "sim_raw.jsonl")
TS = (60, 120, 180)
KEEP = ("b1_own", "b2_net", "b3_feed", "g_rain")

d, states, A, W = design.load()
N = len(states)
app = json.load(open(os.path.join(OUT, "app_results.json")))["full"]["SNBNAR"]
coef = {k: v[0] for k, v in app["coef"].items()}
PHI = app["phi"]


def sim_design(T):
    """X for rows 0..T: intercepts, state trends in tau = row/T, rainy season; row 0 is a January."""
    import pandas as pd
    idx = pd.period_range("2000-01", periods=T + 1, freq="M").strftime("%Y-%m")
    dd = pd.DataFrame(np.zeros((T + 1, N)), index=idx, columns=states)
    return design.design(dd, trend="state", elections=False)


def truth(scen):
    X, xn = sim_design(12)
    names = ["b1_own", "b2_net", "b3_feed"] + xn
    th = np.array([coef[n] for n in names])
    if scen == "B":
        th[1] = 0.0
    return names, th


def one(task):
    scen, T, r = task
    rng = np.random.default_rng([2026, ord(scen), T, r])
    X, xn = sim_design(T)
    names, th = truth(scen)
    gen = NetCountAR(np.zeros((T + 1, N)), W, X, model="softplus", xnames=xn)
    Y = gen.simulate(th, PHI, rng, burn=200)
    t0 = time.time()
    m = NetCountAR(Y, W, X, model="softplus", xnames=xn).fit(multistart=False)
    est = dict(zip(m.names, m.theta)); se = dict(zip(m.names, m.se)); tru = dict(zip(names, th))
    out = {"scen": scen, "T": T, "r": r, "conv": bool(m.opt.success), "sec": time.time() - t0,
           "phi": m.phi, "pers": m.persistence(), "pers_true": float(abs(th[0]) + abs(th[1]) + abs(th[2])),
           "mean_y": float(Y[1:].mean()), "zero_share": float(np.mean(Y[1:] == 0))}
    for k in KEEP:
        out[k] = [float(est[k]), float(se[k]), float(tru[k])]
    a_err = [est[f"a[{s}]"] - tru[f"a[{s}]"] for s in states]
    d_err = [est[f"d[{s}]"] - tru[f"d[{s}]"] for s in states]
    a_z = [(est[f"a[{s}]"] - tru[f"a[{s}]"]) / se[f"a[{s}]"] for s in states]
    d_z = [(est[f"d[{s}]"] - tru[f"d[{s}]"]) / se[f"d[{s}]"] for s in states]
    out["a_bias"], out["a_mse"] = float(np.mean(a_err)), float(np.mean(np.square(a_err)))
    out["d_bias"], out["d_mse"] = float(np.mean(d_err)), float(np.mean(np.square(d_err)))
    out["a_cov"] = float(np.mean(np.abs(a_z) < 1.959964))
    out["d_cov"] = float(np.mean(np.abs(d_z) < 1.959964))
    return out


if __name__ == "__main__":
    RA = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    RB = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    done = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            o = json.loads(line); done.add((o["scen"], o["T"], o["r"]))
    tasks = [(s, T, r) for s, R in (("A", RA), ("B", RB)) for T in TS for r in range(R) if (s, T, r) not in done]
    print(f"{len(tasks)} replications to run ({len(done)} already done)", flush=True)
    t0 = time.time()
    with Pool(os.cpu_count()) as pool, open(RAW, "a") as f:
        for k, o in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            f.write(json.dumps(o) + "\n"); f.flush()
            if (k + 1) % 50 == 0:
                print(f"{k+1}/{len(tasks)}  {time.time()-t0:.0f}s", flush=True)
    print("finished", flush=True)
