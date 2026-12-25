"""Exact disorder-averaged trace moments of the SYK Hamiltonian for 2l <= 8.

m_{2l} = sum over pairings of 2l points of E prod_{ab crossing} (-1)^{|S_a cap S_b|},
with S_1, ..., S_l independent uniform k-subsets of [n].  k must be even.
The expectation is computed exactly (hypergeometric sums) for up to four chords.
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.special import gammaln


def lbinom(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    with np.errstate(invalid="ignore"):
        out = gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)
    return np.where((b >= 0) & (b <= a), out, -np.inf)


class Model:
    def __init__(self, n, k):
        assert n % 2 == 0 and k % 2 == 0 and 2 * k <= n
        self.n, self.k = n, k
        self.lnk = lbinom(n, k)
        j = np.arange(k + 1)
        # f[M] = E (-1)^{|S cap T|} for a fixed set T of size M
        sizes = np.arange(0, min(n, 4 * k) + 1)
        self.f = np.array([np.sum((-1.0) ** j * np.exp(lbinom(m, j) + lbinom(n - m, k - j) - self.lnk))
                           for m in sizes])
        self.q = float(self.f[k])
        self.overlap = np.exp(lbinom(k, j) + lbinom(n - k, k - j) - self.lnk)   # law of |S_1 cap S_2|

    def weight(self, edges, r):
        """E (-1)^{sum_{ab in edges} |S_a cap S_b|} for r <= 4 sets."""
        n, k, f = self.n, self.k, self.f
        E = {frozenset(e) for e in edges}
        has = lambda a, b: frozenset((a, b)) in E
        if r == 1:
            return 1.0
        if r == 2:
            return self.q if has(0, 1) else 1.0
        total = 0.0
        for j in range(k + 1):
            pj = self.overlap[j]
            if pj < 1e-18:
                continue
            s01 = (-1.0) ** j if has(0, 1) else 1.0
            # third set: A elements in S0&S1, B in S0 only, C in S1 only, D outside both
            A = np.arange(j + 1)[:, None, None]
            B = np.arange(k - j + 1)[None, :, None]
            C = np.arange(k - j + 1)[None, None, :]
            D = k - A - B - C
            p = np.exp(lbinom(j, A) + lbinom(k - j, B) + lbinom(k - j, C)
                       + lbinom(n - 2 * k + j, D) - self.lnk)
            sign = np.ones_like(p)
            if has(0, 2):
                sign = sign * (-1.0) ** ((A + B) % 2)
            if has(1, 2):
                sign = sign * (-1.0) ** ((A + C) % 2)
            if r == 3:
                total += pj * s01 * float(np.sum(p * sign))
                continue
            # fourth set: average over it = f[size of the symmetric difference of its neighbours]
            nb = [a for a in range(3) if has(a, 3)]
            in0, in1 = [1, 1, 0, 0], [1, 0, 1, 0]
            sizes = [j, k - j, k - j, n - 2 * k + j]
            chosen = [A, B, C, D]
            odd = 0
            for t in range(4):
                base = (in0[t] if 0 in nb else 0) + (in1[t] if 1 in nb else 0)
                if 2 in nb:
                    odd = odd + ((base + 1) % 2) * chosen[t] + (base % 2) * (sizes[t] - chosen[t])
                else:
                    odd = odd + (base % 2) * sizes[t]
            odd = np.clip(np.broadcast_to(odd, p.shape), 0, len(f) - 1)
            total += pj * s01 * float(np.sum(p * sign * f[odd]))
        return total


def pairings(points):
    if not points:
        yield []
        return
    a = points[0]
    for i in range(1, len(points)):
        for rest in pairings(points[1:i] + points[i + 1:]):
            yield [(a, points[i])] + rest


@lru_cache(maxsize=None)
def graph_types(l):
    """Intersection graphs of the pairings of 2l points, up to isomorphism, with multiplicities."""
    count = {}
    for p in pairings(list(range(2 * l))):
        edges = [(x, y) for x in range(l) for y in range(x + 1, l)
                 if p[x][0] < p[y][0] < p[x][1] < p[y][1] or p[y][0] < p[x][0] < p[y][1] < p[x][1]]
        key = min(tuple(sorted(tuple(sorted((s[a], s[b]))) for a, b in edges))
                  for s in itertools.permutations(range(l)))
        count[key] = count.get(key, 0) + 1
    return count


def triangles(edges, l):
    E = set(edges)
    return sum(1 for a, b, c in itertools.combinations(range(l), 3)
               if (a, b) in E and (a, c) in E and (b, c) in E)


def q_moment(q, l):
    """M_{2l}(q) = sum over pairings of q^crossings."""
    return sum(mult * q ** len(g) for g, mult in graph_types(l).items())


def exact_moment(model, l):
    return sum(mult * model.weight(list(g), l) for g, mult in graph_types(l).items())
