"""Network count autoregressions for a panel of counts: the softplus model used for the
TSNB-NAR (trending softplus negative binomial network autoregression) and a log-linear competitor.

Softplus model, for nodes i = 1..N and times t = 1..T:
    Y_{i,t} | F_{t-1} ~ NegBin(mean lambda_{i,t}, dispersion phi),  Var = lambda + lambda^2/phi
    lambda_{i,t} = s_c(eta_{i,t}),   s_c(x) = c log(1 + exp(x/c))
    eta_{i,t} = x_{i,t}'gamma + b1 Y_{i,t-1} + b2 (W Y_{t-1})_i + b3 lambda_{i,t-1}
x_{i,t} holds the intercepts and covariates; for the TSNB-NAR these are state intercepts,
state trends in rescaled time, a rainy-season indicator and an election-month indicator
(see design.py).

Log-linear network autoregression:
    nu_{i,t} = x_{i,t}'gamma + b1 log(1+Y_{i,t-1}) + b2 (W log(1+Y_{t-1}))_i + b3 nu_{i,t-1},
    lambda_{i,t} = exp(nu_{i,t}).

Mean parameters are estimated by Poisson quasi-maximum likelihood with an analytic score
(recursive derivatives); phi by the moment equation of Christou and Fokianos (2014);
standard errors by a sandwich with the score summed over nodes at each time.
"""
import re
import numpy as np
from scipy import optimize, special, stats

C_SOFT = 1.0
AR_NAMES = {"own": "b1_own", "net": "b2_net", "feed": "b3_feed"}


def softplus(x, c=C_SOFT):
    return c * np.logaddexp(0.0, x / c)


def dsoftplus(x, c=C_SOFT):
    return special.expit(x / c)


class NetCountAR:
    """Y: (T+1, N) counts, row 0 presample. W: (N, N) row-normalised. X: (T+1, N, q) covariates
    including any intercept columns (at least one column). model: 'softplus' or 'loglinear'."""

    def __init__(self, Y, W, X, model="softplus", terms=("own", "net", "feed"), c=C_SOFT, xnames=None):
        self.Y = np.asarray(Y, float)
        self.T1, self.N = self.Y.shape
        self.W = np.asarray(W, float)
        self.X = np.asarray(X, float)
        self.q = self.X.shape[2]
        self.model = model
        self.terms = tuple(terms)
        self.c = c
        Z = np.log1p(self.Y) if model == "loglinear" else self.Y
        self.Zown = Z
        self.Znet = Z @ self.W.T
        self.ar_names = [AR_NAMES[k] for k in self.terms]
        self.xnames = list(xnames) if xnames is not None else [f"x{k}" for k in range(self.q)]
        self.names = self.ar_names + self.xnames
        self.p = len(self.names)
        self.fpos = self.terms.index("feed") if "feed" in self.terms else None
        m0 = np.maximum(self.Y[: min(12, self.T1)].mean(0), 0.5)
        self.state0 = np.log(m0) if model == "loglinear" else m0   # lambda_0 (softplus) or nu_0 (log-linear)

    # ---------------------------------------------------------------- filter
    def filter(self, theta, grad=True, Y=None):
        """lambda (T, N) for t = 1..T and dlambda/dtheta (T, N, p). Optionally on another Y
        of the same shape (used for one-step forecasts on an extended sample)."""
        theta = np.asarray(theta, float)
        if Y is not None:
            Zo = np.log1p(Y) if self.model == "loglinear" else np.asarray(Y, float)
            Zn = Zo @ self.W.T
            X = self.Xfull
        else:
            Zo, Zn, X = self.Zown, self.Znet, self.X
        T = Zo.shape[0] - 1
        N, p, na = self.N, self.p, len(self.terms)
        b3 = theta[self.fpos] if self.fpos is not None else 0.0
        lam = np.empty((T, N))
        dlam = np.empty((T, N, p)) if grad else None
        s_prev = self.state0.copy()             # lambda_{t-1} or nu_{t-1}
        ds_prev = np.zeros((N, p))
        R = np.empty((N, p))
        for t in range(1, T + 1):
            for k, term in enumerate(self.terms):
                R[:, k] = Zo[t - 1] if term == "own" else (Zn[t - 1] if term == "net" else s_prev)
            R[:, na:] = X[t]
            eta = R @ theta
            if self.model == "softplus":
                l = softplus(eta, self.c)
                dl = dsoftplus(eta, self.c)
            else:
                eta = np.minimum(eta, 50.0)
                l = np.exp(eta)
                dl = l
            lam[t - 1] = l
            if grad:
                deta = R + b3 * ds_prev
                if self.model == "softplus":
                    d = dl[:, None] * deta
                    ds_prev = d                          # feedback on lambda
                else:
                    d = dl[:, None] * deta
                    ds_prev = deta                       # feedback on nu
                dlam[t - 1] = d
            s_prev = l if self.model == "softplus" else eta
        return lam, dlam

    # ---------------------------------------------------------------- estimation
    def _obj(self, theta):
        with np.errstate(over="ignore", invalid="ignore"):
            lam, dlam = self.filter(theta)
        y = self.Y[1:]
        if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(dlam))):
            return 1e300, np.zeros(self.p)
        lam = np.maximum(lam, 1e-300)
        ll = np.sum(y * np.log(lam) - lam)
        g = np.einsum("tn,tnp->p", y / lam - 1.0, dlam)
        return -ll, -g

    def start(self, a=(0.3, 0.05, 0.3)):
        """Autoregressive coefficients a; each node intercept set so that the implied
        stationary mean equals the node's sample mean; other covariates at zero."""
        th = np.zeros(self.p)
        dflt = dict(zip(("b1_own", "b2_net", "b3_feed"), a))
        for k, nm in enumerate(self.ar_names):
            th[k] = dflt[nm]
        tot = sum(th[: len(self.terms)])
        y = self.Y[1:]
        m = np.maximum(y.mean(0), 0.5)
        if self.model == "loglinear":
            m = np.log1p(m)
        icpt = [k for k, nm in enumerate(self.xnames) if nm.startswith("a[")]
        na = len(self.terms)
        if len(icpt) == self.N:
            for i, k in enumerate(icpt):
                th[na + k] = (1 - tot) * m[i]
        else:
            th[na] = (1 - tot) * m.mean()
        return th

    def fit(self, start=None, maxiter=10000, multistart=True, inference=True):
        starts = [self.start() if start is None else np.asarray(start, float)]
        if multistart:
            starts += [self.start((0.4, 0.05, 0.4)), self.start((0.2, 0.1, 0.5))]
        best = None
        for th0 in starts:
            r = optimize.minimize(self._obj, th0, jac=True, method="L-BFGS-B",
                                  options={"maxiter": maxiter, "maxfun": 4 * maxiter, "gtol": 1e-8, "ftol": 1e-14})
            if best is None or r.fun < best.fun:
                best = r
        self.opt = best
        self.theta = best.x
        if inference:
            self._inference()
        return self

    def _inference(self):
        th = self.theta
        lam, dlam = self.filter(th)
        y = self.Y[1:]
        self.lam = lam
        n = y.size
        r2 = (y - lam) ** 2
        f = lambda lp: np.sum(r2 / (lam * (1 + lam / np.exp(lp)))) - (n - self.p)
        try:
            self.phi = float(np.exp(optimize.brentq(f, np.log(1e-4), np.log(1e7))))
        except ValueError:
            self.phi = np.inf
        G = dlam.reshape(-1, self.p)
        lv = lam.reshape(-1)
        H = (G / lv[:, None]).T @ G
        S_t = np.einsum("tn,tnp->tp", y / lam - 1.0, dlam)
        B = S_t.T @ S_t
        Hi = np.linalg.pinv(H)
        self.cov = Hi @ B @ Hi
        self.se = np.sqrt(np.maximum(np.diag(self.cov), 0))
        self.qll = float(np.sum(y * np.log(lam) - lam))
        self.nbll = float(np.sum(nb_logpmf(y, lam, self.phi)))
        k = self.p + 1
        self.aic = -2 * self.nbll + 2 * k
        self.bic = -2 * self.nbll + np.log(n) * k

    def persistence(self):
        th = dict(zip(self.names, self.theta))
        return sum(abs(th.get(k, 0.0)) for k in AR_NAMES.values())

    def coef(self, name):
        k = self.names.index(name)
        return self.theta[k], self.se[k]

    # ---------------------------------------------------------------- forecasting
    def onestep(self, Yfull, Xfull, theta=None):
        """One-step-ahead means on an extended sample with fixed parameters."""
        self.Xfull = np.asarray(Xfull, float)
        lam, _ = self.filter(self.theta if theta is None else theta, grad=False, Y=Yfull)
        return lam

    # ---------------------------------------------------------------- simulation
    def simulate(self, theta, phi, rng, burn=200, Ystart=None):
        """Simulate T steps with covariates self.X (rows 1..T) after a burn-in that holds
        the covariates of row 1 fixed. Returns (T+1, N) with row 0 = last burn-in value."""
        theta = np.asarray(theta, float)
        N, na = self.N, len(self.terms)
        T = self.T1 - 1
        th = dict(zip(self.names, theta))
        b1, b2, b3 = th.get("b1_own", 0.0), th.get("b2_net", 0.0), th.get("b3_feed", 0.0)
        gam = theta[na:]
        y = np.zeros(N) if Ystart is None else np.asarray(Ystart, float)
        s = self.state0.copy()
        out = np.zeros((T + 1, N))
        for t in range(-burn, T + 1):
            xt = self.X[max(t, 1)] if t >= 1 else self.X[1]
            zo = np.log1p(y) if self.model == "loglinear" else y
            eta = xt @ gam + b1 * zo + b2 * (self.W @ zo) + b3 * s
            if self.model == "softplus":
                lam = softplus(eta, self.c); s = lam
            else:
                eta = np.minimum(eta, 50.0); lam = np.exp(eta); s = eta
            y = nb_rvs(lam, phi, rng)
            if t >= 0:
                out[t] = y
        return out


# -------------------------------------------------------------------- NB helpers
def nb_logpmf(y, mu, phi):
    if not np.isfinite(phi):
        return stats.poisson.logpmf(y, mu)
    return (special.gammaln(y + phi) - special.gammaln(phi) - special.gammaln(y + 1)
            + phi * np.log(phi / (phi + mu)) + y * np.log(mu / (phi + mu)))


def nb_cdf(y, mu, phi):
    if not np.isfinite(phi):
        return stats.poisson.cdf(y, mu)
    return stats.nbinom.cdf(y, phi, phi / (phi + mu))


def nb_rvs(mu, phi, rng):
    if not np.isfinite(phi):
        return rng.poisson(mu)
    return rng.poisson(rng.gamma(phi, mu / phi))


def rps(y, mu, phi):
    """Ranked probability score of NB(mu, phi) forecasts, elementwise."""
    y = np.asarray(y, float).ravel(); mu = np.asarray(mu, float).ravel()
    K = int(max(y.max(), stats.nbinom.ppf(0.99999, phi, phi / (phi + mu)).max())) + 1
    ks = np.arange(K + 1)[:, None]
    F = stats.nbinom.cdf(ks, phi, (phi / (phi + mu))[None, :])
    return np.sum((F - (ks >= y[None, :])) ** 2, axis=0)


def pit_hist(y, mu, phi, bins=10):
    """Non-randomised PIT histogram (Czado, Gneiting and Held 2009)."""
    y = np.asarray(y, float).ravel(); mu = np.asarray(mu, float).ravel()
    Pm = np.where(y > 0, nb_cdf(y - 1, mu, phi), 0.0)
    P = nb_cdf(y, mu, phi)
    u = np.linspace(0, 1, bins + 1)
    Fbar = []
    for uu in u:
        Fu = np.where(uu <= Pm, 0.0, np.where(uu >= P, 1.0, (uu - Pm) / np.maximum(P - Pm, 1e-300)))
        Fbar.append(Fu.mean())
    return np.diff(np.array(Fbar))


def load_adjacency(path, states, min_shared=3):
    txt = "\n".join(l for l in open(path).read().split("\n") if not l.startswith("#"))
    NAME = r"[A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*)*"
    alias = {"Nasarawa": "Nassarawa", "FCT Abuja": "Federal Capital Territory"}
    idx = {s: i for i, s in enumerate(states)}
    A = np.zeros((len(states), len(states)))
    for s1, s2, cnt in re.findall(rf"({NAME})-({NAME}):(\d+)", txt):
        s1, s2 = alias.get(s1, s1), alias.get(s2, s2)
        if int(cnt) >= min_shared:
            A[idx[s1], idx[s2]] = A[idx[s2], idx[s1]] = 1
    return A
