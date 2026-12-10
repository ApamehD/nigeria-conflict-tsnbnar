"""Split-panel jackknife (Dhaene and Jochmans, 2015) for the TSNB-NAR common parameters.

For each replication of scenario A in 03_simulation.py, the same data are regenerated (same
seed), the model is fitted to the first and second halves of the sample, and the half-panel
estimates are written to output/sim_spj.jsonl. The jackknife estimate 2*full - (half1+half2)/2
is formed in 05_tables.py, where the full-sample fit is read from sim_raw.jsonl.

    python 03b_spj.py [R]
"""
import importlib.util, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from multiprocessing import Pool
from snbnar import NetCountAR

spec = importlib.util.spec_from_file_location("sim3", os.path.join(HERE, "03_simulation.py"))
sim3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim3)
OUT = sim3.OUT; RAW = os.path.join(OUT, "sim_spj.jsonl")


def halves(Y, X, xn, model="softplus"):
    T = Y.shape[0] - 1; h = T // 2
    est = []
    for rows in (slice(0, h + 1), slice(h, T + 1)):
        m = NetCountAR(Y[rows], sim3.W, X[rows], model=model, xnames=xn).fit(multistart=False, inference=False)
        est.append(dict(zip(m.names, m.theta)))
    return est


def one(task):
    scen, T, r = task
    rng = np.random.default_rng([2026, ord(scen), T, r])
    X, xn = sim3.sim_design(T)
    names, th = sim3.truth(scen)
    gen = NetCountAR(np.zeros((T + 1, sim3.N)), sim3.W, X, model="softplus", xnames=xn)
    Y = gen.simulate(th, sim3.PHI, rng, burn=200)
    e1, e2 = halves(Y, X, xn)
    return {"scen": scen, "T": T, "r": r, "h1": {k: float(e1[k]) for k in sim3.KEEP}, "h2": {k: float(e2[k]) for k in sim3.KEEP}}


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    done = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            o = json.loads(line); done.add((o["scen"], o["T"], o["r"]))
    tasks = [("A", T, r) for T in sim3.TS for r in range(R) if ("A", T, r) not in done]
    print(f"{len(tasks)} replications to run", flush=True)
    t0 = time.time()
    with Pool(os.cpu_count()) as pool, open(RAW, "a") as f:
        for k, o in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            f.write(json.dumps(o) + "\n"); f.flush()
            if (k + 1) % 50 == 0:
                print(f"{k+1}/{len(tasks)}  {time.time()-t0:.0f}s", flush=True)
    print("finished", flush=True)
