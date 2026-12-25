"""Figure 2: the spectrum of one sample of H (n = 24, k = 4, both parity blocks)
against the q-Gaussian density with q = q_n and with q = exp(-2k^2/n)."""
import itertools
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def strings(n, k):
    """Each Gamma_S, |S| = k, as i^p X^x Z^z on n/2 qubits (Jordan-Wigner)."""
    gammas = []
    for j in range(n // 2):
        gammas.append((0, 1 << j, (1 << j) - 1))
        gammas.append((1, 1 << j, (1 << (j + 1)) - 1))
    xs, zs, ps = [], [], []
    for subset in itertools.combinations(range(n), k):
        p, x, z = (k * (k - 1) // 2) % 4, 0, 0
        for a in subset:
            pa, xa, za = gammas[a]
            p = (p + pa + 2 * (bin(z & xa).count("1") & 1)) % 4
            x ^= xa
            z ^= za
        xs.append(x)
        zs.append(z)
        ps.append(p)
    return np.array(xs), np.array(zs), np.array(ps)


def hadamard(a):
    h, d = 1, a.shape[-1]
    while h < d:
        a = a.reshape(a.shape[0], -1, 2, h)
        u, v = a[:, :, 0, :].copy(), a[:, :, 1, :]
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(a.shape[0], d)
        h *= 2
    return a


def hamiltonian(n, k, coef):
    d = 1 << (n // 2)
    x, z, p = strings(n, k)
    xs, inverse = np.unique(x, return_inverse=True)
    table = np.zeros((len(xs), d), complex)
    np.add.at(table, (inverse, z), coef * (1j) ** p)
    table = hadamard(table)
    H = np.zeros((d, d), complex)
    b = np.arange(d)
    for r, shift in enumerate(xs):
        H[b ^ shift, b] += table[r]
    return H


def density(q, x):
    """q-Gaussian density on |x| < 2/sqrt(1-q), by the infinite product."""
    e0 = 2 / math.sqrt(1 - q)
    theta = np.arccos(np.clip(x / e0, -1 + 1e-12, 1 - 1e-12))
    d = np.abs(1 - np.exp(2j * theta)) ** 2 / (2 * math.pi)
    for j in range(1, 200):
        d = d * (1 - q ** j) * (1 - 2 * np.cos(2 * theta) * q ** j + q ** (2 * j))
    return d / (e0 * np.sin(theta))


if __name__ == "__main__":
    n, k, seed = 24, 4, 20261224
    m = math.comb(n, k)
    coef = np.random.default_rng(seed).standard_normal(m) / math.sqrt(m)
    H = hamiltonian(n, k, coef)
    assert np.abs(H - H.conj().T).max() < 1e-9
    index = np.arange(1 << (n // 2))
    parity = np.array([bin(i).count("1") & 1 for i in index])
    ev = np.concatenate([np.linalg.eigvalsh(H[np.ix_(index[parity == s], index[parity == s])]) for s in (0, 1)])
    q = sum((-1) ** j * math.comb(k, j) * math.comb(n - k, k - j) for j in range(k + 1)) / m
    qt = math.exp(-2 * k * k / n)
    print(f"n={n} k={k} seed={seed} q_n={q:.6f} exp(-2k^2/n)={qt:.6f}")
    print(f"eigenvalues={len(ev)} m2={np.mean(ev**2):.5f} (sum g^2/m={np.sum(coef**2):.5f}) "
          f"m4={np.mean(ev**4):.5f} (mean 2+q_n={2 + q:.5f}) norm={np.abs(ev).max():.4f} "
          f"2/sqrt(1-q_n)={2 / math.sqrt(1 - q):.4f}")
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.hist(ev, bins=60, range=(-2.6, 2.6), density=True, alpha=0.45, label="one sample")
    for value, style, label in ((q, "k-", "$q=q_n$"), (qt, "C3--", "$q=\\tilde q$")):
        x = np.linspace(-2 / math.sqrt(1 - value), 2 / math.sqrt(1 - value), 600)
        ax.plot(x, density(value, x), style, lw=1.1, label=label)
        total = np.sum(density(value, x)[1:-1]) * (x[1] - x[0])
        assert abs(total - 1) < 1e-3
    ax.set_xlabel("eigenvalue of $H$")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_spectrum.pdf"))
    fig.savefig(os.path.join(out, "fig_spectrum.png"), dpi=150)
