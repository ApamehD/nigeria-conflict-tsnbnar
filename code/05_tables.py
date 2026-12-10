"""LaTeX macros (manuscript/numbers.tex) and tables (manuscript/tab_*.tex) from the outputs."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
import design

OUT = os.path.join(design.ROOT, "output"); MS = os.path.join(design.ROOT, "manuscript")
R = json.load(open(os.path.join(OUT, "app_results.json")))
Z = np.load(os.path.join(OUT, "app_arrays.npz"), allow_pickle=True)
Y = Z["Y"]; A = Z["A"]; W = Z["W"]
st = R["states"]; N = len(st)
macros = {}
TW = {60: "Sixty", 120: "OneTwenty", 180: "OneEighty"}


def f(x, d=3):
    return f"{x:.{d}f}".replace("-", "\\ensuremath{-}") if x < 0 else f"{x:.{d}f}"


def put(name, val):
    macros[name] = val


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def count(n):
    """Counts from one to nine are spelt out, as the journal asks."""
    return WORDS.get(int(n), str(int(n)))


# ---------------------------------------------------------------- data
y = Y[1:]; nat = y.sum(1)
put("Nst", str(N)); put("Tfull", str(y.shape[0])); put("nEdges", str(R["n_edges"]))
put("degMin", count(min(R["degree"]))); put("degMax", str(max(R["degree"])))
put("totEvents", f"{int(y.sum()):,}".replace(",", "{,}"))
put("firstTwelve", f"{int(nat[:12].sum()):,}".replace(",", "{,}")); put("lastTwelve", f"{int(nat[-12:].sum()):,}".replace(",", "{,}"))
put("ratioTwelve", f"{nat[-12:].sum() / nat[:12].sum():.1f}")
put("meanCount", f"{y.mean():.2f}"); put("varCount", f"{y.var():.1f}"); put("zeroShare", f"{100 * np.mean(y == 0):.1f}")
put("stMeanMin", f"{y.mean(0).min():.2f}"); put("stMeanMax", f"{y.mean(0).max():.1f}")
north = ["Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe", "Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto",
         "Zamfara", "Benue", "Kogi", "Kwara", "Nassarawa", "Niger", "Plateau", "Federal Capital Territory"]
put("northShare", f"{100 * sum(y[:, st.index(s)].sum() for s in north) / y.sum():.1f}")
# connectedness of the network
seen, stack = {0}, [0]
while stack:
    i = stack.pop()
    for j in np.nonzero(A[i])[0]:
        if j not in seen:
            seen.add(j); stack.append(j)
assert len(seen) == N, "network not connected"
put("Hout", str(R["H"])); put("nForecast", str(N * R["H"]))

# ---------------------------------------------------------------- main fit
m1 = R["full"]["SNBNAR"]; c1 = m1["coef"]
for k, nm in (("b1_own", "bOne"), ("b2_net", "bTwo"), ("b3_feed", "bThree"), ("g_rain", "gRain"), ("g_elec", "gElec")):
    put(nm, f(c1[k][0])); put(nm + "SE", f"{c1[k][1]:.3f}")
put("phiHat", f"{m1['phi']:.2f}"); put("pers", f"{m1['persistence']:.3f}")
mr2 = np.sqrt(1 + 1 / m1["phi"])
put("rhoTwo", f"{(c1['b1_own'][0] + c1['b2_net'][0]) * mr2 + c1['b3_feed'][0]:.3f}")
put("multLR", f"{R['long_run_multiplier']:.1f}")
put("persC", f"{R['full']['SNBNARc']['persistence']:.3f}")
put("persAR", f"{R['full']['SNBAR']['persistence']:.3f}")
put("persX", f"{R['full']['SNBNARx']['persistence']:.3f}")
put("nUp", str(R["n_trend_up"])); put("nDown", str(R["n_trend_down"]))
put("waldSlope", f"{R['wald_equal_slopes']['stat']:.1f}"); put("waldSlopeDf", str(R["wald_equal_slopes"]["df"]))
put("zNet", f"{R['wald']['b2_net']['z']:.2f}"); put("zRain", f"{R['wald']['g_rain']['z']:.2f}")
put("pElec", f"{R['wald']['g_elec']['p']:.2f}")
put("shareEtaNeg", f"{100 * R['share_eta_negative']:.1f}")
q = R["link_slope_q"]; put("linkQten", f"{q[0]:.2f}"); put("linkMed", f"{q[2]:.2f}"); put("linkMean", f"{R['mean_link_slope']:.2f}")
put("acfMean", f(R["pearson_acf1_mean"], 3)); put("acfMin", f(R["pearson_acf1_range"][0], 2)); put("acfMax", f(R["pearson_acf1_range"][1], 2))
put("moranResid", f"{R['moran_resid_mean']:.3f}"); put("moranSig", f"{100 * R['moran_resid_share_sig']:.1f}")
put("moranLogY", f"{R['moran_logy_mean']:.3f}")
ln = R["full"]["LNAR"]["coef"]
put("lnBOne", f(ln["b1_own"][0])); put("lnBTwo", f(ln["b2_net"][0])); put("lnBThree", f(ln["b3_feed"][0]))
up = sorted([s for s in st if R["trend_slopes"][s][0] / R["trend_slopes"][s][1] > 1.96])
dn = sorted([s for s in st if R["trend_slopes"][s][0] / R["trend_slopes"][s][1] < -1.96])
put("upStates", ", ".join(up[:-1]) + " and " + up[-1]); put("downStates", ", ".join(dn))
put("nUpNorth", str(sum(s in north for s in up)))
ts = R["trend_slopes"]; top = sorted(st, key=lambda s: -ts[s][0])[:2]
put("topSlopeA", top[0]); put("topSlopeAval", f"{ts[top[0]][0]:.1f}"); put("topSlopeB", top[1]); put("topSlopeBval", f"{ts[top[1]][0]:.1f}")
# c sensitivity
cs = R["c_sensitivity"]; aics = {float(k): v["aic"] for k, v in cs.items()}
put("cBest", f"{min(aics, key=aics.get):g}")
put("cAicTwo", f"{aics[2.0] - aics[1.0]:.1f}"); put("cAicHalf", f"{aics[0.5] - aics[1.0]:.1f}")
put("cAicEight", f"{aics[8.0] - aics[1.0]:.1f}")
put("cBtwoLo", f"{cs['0.25']['b2'][0]:.3f}"); put("cBtwoHi", f"{cs['8.0']['b2'][0]:.3f}")
put("cPersLo", f"{cs['0.25']['persistence']:.3f}"); put("cPersHi", f"{cs['8.0']['persistence']:.3f}")
# spillovers
sp = R["spillover"]; tot = np.array(sp["total_12m"]); sh = np.array(sp["share_other_states"])
put("spillMin", f"{100 * sh.min():.0f}"); put("spillMax", f"{100 * sh.max():.0f}"); put("spillMed", f"{100 * np.median(sh):.0f}")
put("spillMaxState", st[int(np.argmax(sh))]); put("spillMinState", st[int(np.argmin(sh))])
put("respMin", f"{tot.min():.2f}"); put("respMax", f"{tot.max():.2f}"); put("respMaxState", st[int(np.argmax(tot))])
put("respMed", f"{np.median(tot):.2f}")
lamS = Z["lam_snbnar"][-1]; lmx = np.maximum(lamS, 1e-12); etaS = lmx + np.log(-np.expm1(-lmx))
slopeS = 1 / (1 + np.exp(-etaS)); jmax = int(np.argmax(sh))
put("spillOwnSlope", f"{slopeS[jmax]:.2f}")
put("spillNbrSlopeMin", f"{slopeS[np.nonzero(A[jmax])[0]].min():.2f}")
put("spillNbrCount", count(A[jmax].sum()))
# in-sample comparison
put("aicGain", f"{R['full']['LNAR']['aic'] - m1['aic']:.1f}")
put("aicCommon", f"{R['full']['SNBNARc']['aic'] - m1['aic']:.1f}")
put("bicCommon", f"{m1['bic'] - R['full']['SNBNARc']['bic']:.1f}")

# ---------------------------------------------------------------- forecasts
sc = R["forecast"]["scores"]; dm = R["forecast"]["dm"]
put("fcLogs", f"{sc['SNBNAR']['logs']:.3f}"); put("fcRps", f"{sc['SNBNAR']['rps']:.3f}"); put("fcCov", f"{100 * sc['SNBNAR']['cover90']:.1f}")
put("fcLogsLN", f"{sc['LNAR']['logs']:.3f}"); put("fcRpsLN", f"{sc['LNAR']['rps']:.3f}")
put("fcMaeLN", f"{sc['LNAR']['mae']:.2f}"); put("fcMae", f"{sc['SNBNAR']['mae']:.2f}")
put("fcPoisLogs", f"{sc['SNBNAR']['pois_logs']:.3f}")
put("dmLN", f"{dm['LNAR']['p_one_sided']:.2f}"); put("dmAR", f"{dm['SNBAR']['p_one_sided']:.3f}")
put("dmX", "<0.001" if dm["SNBNARx"]["p_one_sided"] < 0.001 else f"{dm['SNBNARx']['p_one_sided']:.3f}")
put("dmGLM", "<0.001" if dm["NBGLM"]["p_one_sided"] < 0.001 else f"{dm['NBGLM']['p_one_sided']:.3f}")
put("winsLN", count(dm["LNAR"]["wins"])); put("winsAR", count(dm["SNBAR"]["wins"]))

LAB = {"SNBNAR": "TSNB-NAR", "SNBAR": "TSNB-NAR, $\\beta_2=0$", "SNBNARx": "TSNB-NAR, $\\beta_3=0$",
       "SNBNARc": "TSNB-NAR, common trend", "LNAR": "Log-linear NAR", "NBGLM": "NB regression (static)"}
rows = []
for k in ("SNBNAR", "SNBAR", "SNBNARx", "SNBNARc", "LNAR", "NBGLM"):
    m = R["full"][k]; s = sc[k]
    p = "--" if k == "SNBNAR" else ("$<$0.001" if dm[k]["p_one_sided"] < 0.001 else f"{dm[k]['p_one_sided']:.3f}")
    rows.append(f"{LAB[k]} & {m['p'] + 1} & {m['persistence']:.3f} & {m['aic']:.1f} & {m['bic']:.1f} & "
                f"{s['logs']:.3f} & {s['rps']:.3f} & {s['mae']:.2f} & {100 * s['cover90']:.1f} & {p} \\\\")
open(os.path.join(MS, "tab_models.tex"), "w").write("\n".join(rows) + "\n\\bottomrule\n")

# coefficient table: TSNB-NAR and log-linear NAR
cr = []
for k, lab in (("b1_own", "Own lag $\\beta_1$"), ("b2_net", "Network $\\beta_2$"), ("b3_feed", "Feedback $\\beta_3$"),
               ("g_rain", "Rainy season $\\gamma_1$"), ("g_elec", "Election months $\\gamma_2$")):
    a, b = c1[k], ln[k]
    cr.append(f"{lab} & {f(a[0])} & ({a[1]:.3f}) & {f(b[0])} & ({b[1]:.3f}) \\\\")
cr.append("\\midrule")
cr.append(f"Dispersion $\\phi$ & {m1['phi']:.2f} & & {R['full']['LNAR']['phi']:.2f} & \\\\")
cr.append(f"Persistence $\\rho$ & {m1['persistence']:.3f} & & {R['full']['LNAR']['persistence']:.3f} & \\\\")
cr.append(f"States with trend $>0$ / $<0$ at 5\\% & {R['n_trend_up']} / {R['n_trend_down']} & & "
          f"{sum(ln[f'd[{s}]'][0] / ln[f'd[{s}]'][1] > 1.96 for s in st)} / {sum(ln[f'd[{s}]'][0] / ln[f'd[{s}]'][1] < -1.96 for s in st)} & \\\\")
open(os.path.join(MS, "tab_coef.tex"), "w").write("\n".join(cr) + "\n\\bottomrule\n")

# ---------------------------------------------------------------- application: jackknife and bent trends
spj = json.load(open(os.path.join(OUT, "app_spj.json")))
put("spjBOne", f"{spj['spj']['b1_own']:.3f}"); put("spjBTwo", f"{spj['spj']['b2_net']:.3f}"); put("spjBThree", f"{spj['spj']['b3_feed']:.3f}")
put("spjPers", f"{spj['spj_persistence']:.2f}")
put("halfBThreeA", f"{spj['half1']['b3_feed'][0]:.2f}"); put("halfBThreeB", f"{spj['half2']['b3_feed'][0]:.2f}")
put("halfBOneA", f"{spj['half1']['b1_own'][0]:.2f}"); put("halfBOneB", f"{spj['half2']['b1_own'][0]:.2f}")
if os.path.exists(os.path.join(OUT, "app_hinge.json")):
    hg = json.load(open(os.path.join(OUT, "app_hinge.json")))
    put("hingePers", f"{hg['persistence']:.3f}"); put("hingeAicDiff", f"{m1['aic'] - hg['aic']:.1f}")
    put("hingeBicDiff", f"{hg['bic'] - m1['bic']:.1f}")
    put("hingeBTwo", f"{hg['coef']['b2_net'][0]:.3f}"); put("hingeBTwoSE", f"{hg['coef']['b2_net'][1]:.3f}")
    put("hingeBOne", f"{hg['coef']['b1_own'][0]:.3f}"); put("hingeBThree", f"{hg['coef']['b3_feed'][0]:.3f}")
    put("hingeWald", f"{hg['wald_hinge']['stat']:.1f}"); put("hingeWaldP", "<0.001" if hg['wald_hinge']['p'] < 0.001 else f"={hg['wald_hinge']['p']:.3f}")

# ---------------------------------------------------------------- simulation
simmac = {}
def sput(k, v):
    simmac[k] = v
raw = os.path.join(OUT, "sim_raw.jsonl"); rawj = os.path.join(OUT, "sim_spj.jsonl")
KEEP = ("b1_own", "b2_net", "b3_feed", "g_rain")
if os.path.exists(raw):
    Sall = pd.DataFrame([json.loads(l) for l in open(raw)])
    S = Sall[Sall.conv]
    J = pd.DataFrame([json.loads(l) for l in open(rawj)]) if os.path.exists(rawj) else pd.DataFrame(columns=["scen", "T", "r"])
    rows = []
    for T in (60, 120, 180):
        s = S[(S.scen == "A") & (S["T"] == T)]
        if len(s) == 0:
            continue
        line = f"{T} & QMLE & {len(s)}"
        for k in KEEP:
            est = np.array([v[0] for v in s[k]]); se = np.array([v[1] for v in s[k]]); tru = s[k].iloc[0][2]
            bias = est.mean() - tru; rmse = np.sqrt(((est - tru) ** 2).mean()); cov = np.mean(np.abs(est - tru) / se < 1.959964)
            line += f" & {f(bias)} & {rmse:.3f} & {100 * cov:.1f}"
            nm = {"b1_own": "One", "b2_net": "Two", "b3_feed": "Three", "g_rain": "Rain"}[k]
            sput(f"simBias{nm}{TW[T]}", f(bias)); sput(f"simCov{nm}{TW[T]}", f"{100 * cov:.1f}")
            sput(f"simRatio{nm}{TW[T]}", f"{se.mean() / est.std(ddof=1):.2f}")
            sput(f"simRmse{nm}{TW[T]}", f"{rmse:.3f}")
        rows.append(line + " \\\\")
        j = J[(J.scen == "A") & (J["T"] == T)] if len(J) else J
        if len(j):
            mj = s.merge(j, on=["scen", "T", "r"])
            line = f" & SPJ & {len(mj)}"
            for k in KEEP:
                full = np.array([v[0] for v in mj[k]]); se = np.array([v[1] for v in mj[k]]); tru = mj[k].iloc[0][2]
                hbar = 0.5 * (np.array([h[k] for h in mj.h1]) + np.array([h[k] for h in mj.h2]))
                est = 2 * full - hbar
                bias = est.mean() - tru; rmse = np.sqrt(((est - tru) ** 2).mean()); cov = np.mean(np.abs(est - tru) / se < 1.959964)
                line += f" & {f(bias)} & {rmse:.3f} & {100 * cov:.1f}"
                nm = {"b1_own": "One", "b2_net": "Two", "b3_feed": "Three", "g_rain": "Rain"}[k]
                sput(f"spjBias{nm}{TW[T]}", f(bias)); sput(f"spjCov{nm}{TW[T]}", f"{100 * cov:.1f}"); sput(f"spjRmse{nm}{TW[T]}", f"{rmse:.3f}")
            rows.append(line + " \\\\")
            sput(f"spjN{TW[T]}", str(len(mj)))
        rows.append("\\addlinespace")
        sput(f"simAcov{TW[T]}", f"{100 * s.a_cov.mean():.1f}"); sput(f"simDcov{TW[T]}", f"{100 * s.d_cov.mean():.1f}")
        sput(f"simPhiBias{TW[T]}", f(s.phi.mean() - R["full"]["SNBNAR"]["phi"], 2))
        sput(f"simPersBias{TW[T]}", f(s.pers.mean() - s.pers_true.iloc[0], 3))
        sput(f"simN{TW[T]}", str(len(s)))
    if rows and rows[-1] == "\\addlinespace":
        rows = rows[:-1]
    open(os.path.join(MS, "tab_sim.tex"), "w").write("\n".join(rows) + "\n\\bottomrule\n")
    srows = []
    for T in (60, 120, 180):
        a = S[(S.scen == "A") & (S["T"] == T)]; b = S[(S.scen == "B") & (S["T"] == T)]
        if len(a) == 0 or len(b) == 0:
            continue
        za = np.array([v[0] / v[1] for v in a.b2_net]); zb = np.array([v[0] / v[1] for v in b.b2_net])
        srows.append(f"{T} & {len(b)} & {100 * np.mean(np.abs(zb) > 1.959964):.1f} & {len(a)} & {100 * np.mean(np.abs(za) > 1.959964):.1f} \\\\")
        sput(f"simSize{TW[T]}", f"{100 * np.mean(np.abs(zb) > 1.959964):.1f}"); sput(f"simPower{TW[T]}", f"{100 * np.mean(np.abs(za) > 1.959964):.1f}")
    open(os.path.join(MS, "tab_size.tex"), "w").write("\n".join(srows) + "\n\\bottomrule\n")
    sput("simConv", f"{100 * Sall.conv.mean():.1f}"); sput("simNfit", f"{len(Sall):,}".replace(",", "{,}"))
    sput("simMeanY", f"{S.mean_y.mean():.1f}"); sput("simZeros", f"{100 * S.zero_share.mean():.1f}")
    sput("simRA", str(int((S.scen == "A").groupby(S["T"]).sum().max())))
    sput("simRB", str(int((S.scen == "B").groupby(S["T"]).sum().max())))
    sput("spjR", str(int(J.groupby("T").size().max())) if len(J) else "0")
with open(os.path.join(MS, "simnumbers.tex"), "w") as fh:
    for k, v in simmac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

with open(os.path.join(MS, "numbers.tex"), "w") as fh:
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(macros), "macros written")
