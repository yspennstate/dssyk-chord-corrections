"""Exact checks of the Fock space representation and of the norm bounds on small systems.

a^* = m^{-1/2} sum_S a_S^* on occupation states, with a_S^*|r> = prod_{T<S} eps_{ST}^{r_T} sqrt(r_S+1) |r+e_S>.
Checked: (i) <Omega,(a+a^*)^{2l} Omega> equals the sum over chord diagrams;
(ii) w_h (1 - rho_- h) <= beta_h^2 <= b_h^2 <= w_h (1 + rho_+ h).
"""
import itertools
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from weights import pairings

TOL = 1e-9


def run(n, k, L):
    sets = [frozenset(c) for c in itertools.combinations(range(n), k)]
    m = len(sets)
    eps = np.array([[(-1) ** len(S & T) for T in sets] for S in sets])
    q = eps.sum() / m ** 2
    u = np.ones(m) / math.sqrt(m)
    P = np.eye(m) - np.outer(u, u)
    ev = np.linalg.eigvalsh(P @ (eps / m) @ P)
    rp, rm = max(ev.max(), 0.0), max(-ev.min(), 0.0)
    assert q >= 0
    print(f"n={n} k={k} m={m} q={q:.6f} rho+={rp:.6f} rho-={rm:.6f} (2k/n={2 * k / n:.3f})")
    basis = [[tuple([0] * m)]]
    index = [{basis[0][0]: 0}]
    for h in range(1, L + 1):
        seen = {}
        for r in basis[h - 1]:
            for i in range(m):
                s = r[:i] + (r[i] + 1,) + r[i + 1:]
                if s not in seen:
                    seen[s] = len(seen)
        basis.append(list(seen))
        index.append(seen)
    C = []
    for h in range(L):
        rows, cols, vals = [], [], []
        for c, r in enumerate(basis[h]):
            odd = [j for j in range(m) if r[j] % 2]
            for i in range(m):
                sign = 1
                for j in odd:
                    if j < i and eps[i, j] < 0:
                        sign = -sign
                rows.append(index[h + 1][r[:i] + (r[i] + 1,) + r[i + 1:]])
                cols.append(c)
                vals.append(sign * math.sqrt(r[i] + 1) / math.sqrt(m))
        C.append(sp.csr_matrix((vals, (rows, cols)), shape=(len(basis[h + 1]), len(basis[h]))))
    ok = True
    v = np.ones(1)
    for h in range(L):
        y = C[h] @ v
        beta2 = float(y @ y)
        v = y / math.sqrt(beta2)
        M = C[h]
        if min(M.shape) <= 400:
            b2 = np.linalg.norm(M.toarray(), 2) ** 2
        else:
            b2 = svds(M, k=1, return_singular_vectors=False, tol=1e-12)[0] ** 2
        w = sum(q ** s for s in range(h + 1))
        lo, hi = w * (1 - rm * h), w * (1 + rp * h)
        good = lo - TOL <= beta2 <= b2 + TOL and b2 <= hi + TOL
        ok &= good
        print(f"   h={h}: {lo:.6f} <= beta^2={beta2:.6f} <= b^2={b2:.6f} <= {hi:.6f}  {'PASS' if good else 'FAIL'}")
    # moments on the Fock space against the sum over chord diagrams
    for l in range(1, L + 1):
        vec = [np.ones(1)] + [np.zeros(len(basis[h])) for h in range(1, l + 1)]
        for step in range(2 * l):
            new = [np.zeros(len(basis[h])) for h in range(l + 1)]
            for h in range(l + 1):
                if h < l:
                    new[h + 1] += C[h] @ vec[h]
                if h > 0:
                    new[h - 1] += C[h - 1].T @ vec[h]
            vec = new
        fock = float(vec[0][0])
        diag = 0.0
        for p in pairings(list(range(2 * l))):
            cr = [(x, y) for x in range(l) for y in range(l) if p[x][0] < p[y][0] < p[x][1] < p[y][1]]
            used = sorted({t for e in cr for t in e})
            if not cr:
                diag += 1.0
                continue
            expr = ",".join("abcdef"[x] + "abcdef"[y] for x, y in cr) + "->"
            diag += np.einsum(expr, *([eps.astype(float)] * len(cr)), optimize=True) / m ** len(used)
        good = abs(fock - diag) < TOL * max(1.0, diag)
        ok &= good
        print(f"   m_{2 * l}: Fock {fock:.10f}  diagrams {diag:.10f}  {'PASS' if good else 'FAIL'}")
    return ok


if __name__ == "__main__":
    results = [run(*case) for case in [(8, 2, 5), (8, 4, 3), (10, 4, 3), (12, 2, 4)]]
    print("all checks passed" if all(results) else "SOME CHECK FAILED")
    raise SystemExit(0 if all(results) else 1)
