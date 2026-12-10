"""Figures for the paper (PNG, 400 dpi, 5.5 in = Thailand Statistician B5 text width).
fig1_data.png      national monthly event totals and the state network
fig2_fit.png       observed counts, one-step fits and hold-out forecasts for four states
fig3_maps.png      state trend slopes and 12-month spillover shares
fig4_pit.png       PIT histograms of three fitted models
Each function returns the figure; save_all() writes them.
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.colors import LogNorm, TwoSlopeNorm, Normalize
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
FIG = os.path.join(ROOT, "figures"); OUT = os.path.join(ROOT, "output")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "axes.titlelocation": "left", "legend.frameon": False})
W_IN = 5.5
C_MAIN, C_ALT, C_OBS = "#1f4e9c", "0.45", "0.2"
R = json.load(open(os.path.join(OUT, "app_results.json")))
Z = np.load(os.path.join(OUT, "app_arrays.npz"), allow_pickle=True)
STATES, MONTHS, H = R["states"], R["months"], R["H"]
DATES = pd.PeriodIndex(MONTHS, freq="M").to_timestamp() + pd.Timedelta(days=14)
ALIAS = {"Nasarawa": "Nassarawa"}


def letter(ax, s, dx=-0.14):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def geometry():
    geo, cen = {}, {}
    for line in open(os.path.join(ROOT, "data", "raw", "nga_adm1_simplified.txt")):
        name, lon, lat, parts = line.rstrip("\n").split(";")
        name = ALIAS.get(name, name)
        geo[name] = [np.array([[float(v) for v in pt.split()] for pt in part.split(",")]) for part in parts.split("|")]
        cen[name] = (float(lon), float(lat))
    return geo, cen


def draw_map(ax, values, cmap, norm, outline=None):
    geo, _ = geometry()
    patches, vals, edge, lw = [], [], [], []
    for s, v in zip(STATES, values):
        for ring in geo[s]:
            patches.append(Polygon(ring, closed=True)); vals.append(v)
    pc = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.4)
    pc.set_array(np.array(vals)); ax.add_collection(pc)
    if outline is not None:
        hi = [Polygon(r, closed=True) for s, o in zip(STATES, outline) if o for r in geo[s]]
        ax.add_collection(PatchCollection(hi, facecolor="none", edgecolor="black", linewidth=0.9))
    ax.set_xlim(2.5, 14.8); ax.set_ylim(4.1, 14.0); ax.set_aspect("equal"); ax.axis("off")
    return pc


def fig1():
    Y = Z["Y"]; A = Z["A"]
    nat = Y[1:].sum(1)
    fig = plt.figure(figsize=(W_IN, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.16)
    ax = fig.add_subplot(gs[0]); axm = fig.add_subplot(gs[1])
    ax.axvspan(DATES[-H] - pd.Timedelta(days=15), DATES[-1] + pd.Timedelta(days=15), color="0.9", lw=0, zorder=0)
    ax.plot(DATES[1:], nat, color=C_MAIN, lw=1.1)
    ax.text(DATES[-H] - pd.Timedelta(days=10), nat.max() * 1.02, "hold-out", ha="right", va="top", fontsize=7, color="0.35")
    ax.set_ylabel("Events per month (all states)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0, nat.max() * 1.06); ax.margins(x=0.02)
    ax.set_title("Totals rose more than fivefold")
    mean_state = Y[1:].mean(0)
    pc = draw_map(axm, mean_state, plt.get_cmap("YlOrRd"), LogNorm(0.5, 60))
    _, cen = geometry()
    segs = [[cen[STATES[i]], cen[STATES[j]]] for i in range(len(STATES)) for j in range(i + 1, len(STATES)) if A[i, j]]
    axm.add_collection(LineCollection(segs, colors="0.15", linewidths=0.45, alpha=0.8))
    xy = np.array([cen[s] for s in STATES])
    axm.scatter(xy[:, 0], xy[:, 1], s=3, color="0.1", zorder=3, lw=0)
    axm.set_title("Busiest states and their neighbours", x=0.06)
    cb = fig.colorbar(pc, ax=axm, orientation="horizontal", fraction=0.05, pad=0.02, aspect=30, ticks=[1, 3, 10, 30])
    cb.ax.set_xticklabels(["1", "3", "10", "30"]); cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.4)
    cb.set_label("Mean events per month", fontsize=8)
    letter(ax, "a", -0.2); letter(axm, "b", -0.04)
    return fig


SHOW = ["Borno", "Zamfara", "Plateau", "Delta"]


def fig2():
    Y = Z["Y"]; lam = Z["lam_snbnar"]
    fig, axs = plt.subplots(2, 2, figsize=(W_IN, 3.6), sharex=True, gridspec_kw={"hspace": 0.32, "wspace": 0.22})
    d_in = DATES[1:len(DATES) - H]; d_out = DATES[len(DATES) - H:]
    for ax, s in zip(axs.ravel(), SHOW):
        i = STATES.index(s)
        ax.axvspan(d_out[0] - pd.Timedelta(days=15), d_out[-1] + pd.Timedelta(days=15), color="0.92", lw=0, zorder=0)
        ax.plot(DATES[1:], Y[1:, i], color=C_OBS, lw=0.6, marker="o", ms=1.6, label="observed")
        ax.plot(d_in, lam[: len(d_in), i], color=C_MAIN, lw=1.0, label="TSNB-NAR one-step mean")
        ax.fill_between(d_out, Z["fc_SNBNAR_lo"][:, i], Z["fc_SNBNAR_hi"][:, i], color=C_MAIN, alpha=0.18, lw=0,
                        label="TSNB-NAR 90% forecast interval")
        ax.plot(d_out, Z["fc_SNBNAR_mu"][:, i], color=C_MAIN, lw=1.2)
        ax.plot(d_out, Z["fc_LNAR_mu"][:, i], color=C_ALT, lw=1.0, ls=(0, (3, 1.5)), label="log-linear NAR forecast")
        ax.set_title(s); ax.set_ylim(0, None); ax.margins(x=0.01)
        ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axs[:, 0]:
        ax.set_ylabel("Events per month")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07), handlelength=1.8, columnspacing=1.2)
    return fig


def fig3():
    ts = R["trend_slopes"]
    slope = np.array([ts[s][0] for s in STATES]); z = np.array([ts[s][0] / ts[s][1] for s in STATES])
    share = 100 * np.array(R["spillover"]["share_other_states"])
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.75), gridspec_kw={"wspace": 0.18})
    lim = np.max(np.abs(slope))
    pc = draw_map(axs[0], slope, plt.get_cmap("RdBu_r"), TwoSlopeNorm(0, -lim, lim), outline=np.abs(z) > 1.96)
    cb = fig.colorbar(pc, ax=axs[0], orientation="horizontal", fraction=0.05, pad=0.02, aspect=30)
    cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.4)
    cb.set_label("Trend slope $\\delta_i$", fontsize=8)
    axs[0].set_title("Rising trends are mostly northern", x=0.06)
    pc2 = draw_map(axs[1], share, plt.get_cmap("Blues"), Normalize(0, 60))
    cb2 = fig.colorbar(pc2, ax=axs[1], orientation="horizontal", fraction=0.05, pad=0.02, aspect=30)
    cb2.ax.tick_params(labelsize=7); cb2.outline.set_linewidth(0.4)
    cb2.set_label("Response outside the state (%)", fontsize=8)
    axs[1].set_title("Share of a shock felt elsewhere", x=0.06)
    letter(axs[0], "a", -0.02); letter(axs[1], "b", -0.02)
    return fig


def fig4():
    pits = R["pit_insample"]
    lab = {"SNBNAR": "TSNB-NAR", "LNAR": "Log-linear NAR", "NBGLM": "NB regression (static)"}
    fig, axs = plt.subplots(1, 3, figsize=(W_IN, 1.75), sharey=True, gridspec_kw={"wspace": 0.14})
    edges = np.linspace(0, 1, 11)
    for ax, k in zip(axs, ("SNBNAR", "LNAR", "NBGLM")):
        ax.bar(edges[:-1], pits[k], width=0.1, align="edge", color=C_MAIN if k == "SNBNAR" else "0.6",
               edgecolor="white", linewidth=0.5)
        ax.axhline(0.1, color="0.2", lw=0.8, ls=(0, (3, 2)))
        ax.set_title(lab[k]); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("PIT")
    axs[0].set_ylabel("Relative frequency"); axs[0].set_ylim(0, 0.16)
    return fig


FIGS = {"fig1_data": fig1, "fig2_fit": fig2, "fig3_maps": fig3, "fig4_pit": fig4}


def save_all():
    for name, f in FIGS.items():
        fig = f(); fig.savefig(os.path.join(FIG, name + ".png")); plt.close(fig)


if __name__ == "__main__":
    save_all()
