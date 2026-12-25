"""Figure 3: the low temperature asymptotic of the q-Gaussian partition function (Lemma 12)."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def log_partition(lam, beta):
    """log Z_q(beta), q = exp(-lam), from the dual form of the density (equation for theta in (0, pi))."""
    q = math.exp(-lam)
    e0 = 2.0 / math.sqrt(1.0 - q)
    theta = np.linspace(0.0, min(math.pi, 40 * lam), 200001)[1:]
    s = np.zeros_like(theta)
    for r in range(-4, 7):
        s += (-1) ** (r + 1) * np.exp(-((2 * theta - (2 * r - 1) * math.pi) ** 2 - math.pi ** 2) / (2 * lam))
    dens = np.sin(theta) * s
    ex = beta * e0 * (np.cos(theta) - 1)
    top = ex.max()
    integral = np.sum(dens * np.exp(ex - top)) * (theta[1] - theta[0])
    return (math.log(integral) + top + beta * e0 - math.pi ** 2 / (2 * lam)
            + math.log(math.sqrt(2 * math.pi / lam) / math.pi) + lam / 8)


def log_partition_series(lam, beta, terms=80):
    """The same from the moments: sum beta^{2l}/(2l)! M_{2l}(q), M by the Dyck path recursion."""
    q = math.exp(-lam)
    logs = [0.0]
    x = np.zeros(terms + 2)
    x[0] = 1.0
    logn = 0.0
    w = (1 - q ** (np.arange(terms + 1) + 1)) / (1 - q)
    for step in range(1, 2 * terms + 1):
        y = np.zeros(terms + 2)
        y[1:terms + 1] += x[:terms] * w[:terms]      # step up from height h has weight w_h
        y[:terms] += x[1:terms + 1]
        scale = y.max()
        x = y / scale
        logn += math.log(scale)
        if step % 2 == 0:
            logs.append(logn + math.log(x[0]) + step * math.log(beta) - math.lgamma(step + 1))
    top = max(logs)
    assert logs[-1] < top - 40                        # series converged
    return top + math.log(sum(math.exp(a - top) for a in logs))


def log_asymptotic(lam, s):
    beta = s * lam ** -1.5
    e0 = 2.0 / math.sqrt(-math.expm1(-lam))
    return (math.log(math.sqrt(2) * math.pi) + 1.5 * math.log(lam / s) + beta * e0
            - math.pi ** 2 / (2 * lam) + math.pi ** 2 / s)


if __name__ == "__main__":
    for lam, beta in [(0.5, 6.0), (1.0, 10.0)]:
        a, b = log_partition(lam, beta), log_partition_series(lam, beta)
        print(f"check lam={lam} beta={beta}: integral {a:.9f} series {b:.9f} difference {abs(a - b):.1e}")
        assert abs(a - b) < 1e-6
    lams = np.exp(np.linspace(math.log(3e-4), math.log(0.3), 25))
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for s, colour in ((1.0, "C0"), (5.0, "C1"), (20.0, "C2")):
        ratio = [math.exp(log_partition(lam, s * lam ** -1.5) - log_asymptotic(lam, s)) for lam in lams]
        ax.semilogx(lams, ratio, color=colour, label=f"$s={s:g}$")
        for lam in (0.3, 0.03, 0.003, 3e-4):
            r = math.exp(log_partition(lam, s * lam ** -1.5) - log_asymptotic(lam, s))
            print(f"s={s:g} lam={lam:g}: Z/asymptotic = {r:.5f}")
    ax.axhline(1, color="k", lw=0.7, ls=":")
    ax.set_xlabel("$\\lambda=-\\log q$")
    ax.set_ylabel("$Z_q(s\\lambda^{-3/2})$ / right side")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_schwarzian.pdf"))
    fig.savefig(os.path.join(out, "fig_schwarzian.png"), dpi=150)
