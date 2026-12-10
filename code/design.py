"""Shared data and design helpers for the application and the figures."""
import os
import numpy as np
import pandas as pd
from snbnar import load_adjacency

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "raw", "acled_events_state_month_2012_2026.csv")
ADJ = os.path.join(ROOT, "data", "raw", "nga_adm1_adjacency_codab.txt")
START, END = "2018-01", "2026-11"          # 2018-01 is the presample month
ELECTION_MONTHS = ["2019-02", "2019-03", "2023-02", "2023-03"]   # general and governorship elections
RAINY = [5, 6, 7, 8, 9, 10]
ZONE = {  # geopolitical zones
    "NC": ["Benue", "Federal Capital Territory", "Kogi", "Kwara", "Nassarawa", "Niger", "Plateau"],
    "NE": ["Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe"],
    "NW": ["Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"],
    "SE": ["Abia", "Anambra", "Ebonyi", "Enugu", "Imo"],
    "SS": ["Akwa Ibom", "Bayelsa", "Cross River", "Delta", "Edo", "Rivers"],
    "SW": ["Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo"],
}


def load(start=START, end=END):
    d = pd.read_csv(DATA, index_col=0).loc[start:end]
    states = list(d.columns)
    A = load_adjacency(ADJ, states)
    W = A / A.sum(1, keepdims=True)
    return d, states, A, W


def design(d, trend_end=None, trend="state", elections=True):
    """Covariates X (T+1, N, q): state intercepts, trends in rescaled time tau = row/trend_end
    (trend = 'state': one slope per state; 'common': one slope; None: no trend),
    rainy season (May-October) and election months. A linear rescaling of tau changes only
    the slope's units, not the fit."""
    T1, N = d.shape
    mon = pd.PeriodIndex(d.index, freq="M")
    te = (T1 - 1) if trend_end is None else trend_end
    tau = np.arange(T1) / te
    rain = np.isin(mon.month, RAINY).astype(float)
    elec = np.isin(mon.strftime("%Y-%m"), ELECTION_MONTHS).astype(float)
    cols, names = [], []
    for i, s in enumerate(d.columns):
        e = np.zeros((T1, N)); e[:, i] = 1.0
        cols.append(e); names.append(f"a[{s}]")
    if trend == "state":
        for i, s in enumerate(d.columns):
            e = np.zeros((T1, N)); e[:, i] = tau
            cols.append(e); names.append(f"d[{s}]")
    elif trend == "common":
        cols.append(np.repeat(tau[:, None], N, 1)); names.append("d_common")
    extra = [(rain, "g_rain")] + ([(elec, "g_elec")] if elections else [])
    for c, nm in extra:
        cols.append(np.repeat(c[:, None], N, 1)); names.append(nm)
    return np.stack(cols, axis=2), names
