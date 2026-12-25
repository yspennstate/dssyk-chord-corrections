"""Figure 1: the first finite-n correction of Theorem 1, both forms, against exact moments."""
import itertools
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weights import Model, graph_types, triangles, q_moment, exact_moment

# n = (4j)^2, so that k = sqrt(n)/2 and k = sqrt(n) are even
NS = [144, 256, 576, 1024, 2304, 4096, 9216, 16384, 36864]
fig, ax = plt.subplots(2, 2, figsize=(8.2, 5.6), sharex=True)
for col, l in enumerate((3, 4)):
    for c, colour in ((0.5, "C0"), (1.0, "C3")):
        qinf = math.exp(-2 * c * c)
        tri = sum(m * triangles(g, l) * qinf ** len(g) for g, m in graph_types(l).items() if triangles(g, l))
        cr2tri = sum(m * (len(g) + 2 * triangles(g, l)) * qinf ** len(g) for g, m in graph_types(l).items())
        xs, y_q, y_t, r_q, r_t = [], [], [], [], []
        for n in NS:
            k = int(round(c * math.sqrt(n)))
            if k % 2:
                continue
            md = Model(n, k)
            m = exact_moment(md, l)
            qt = math.exp(-2 * k * k / n)
            a = m - q_moment(md.q, l)
            b = m - q_moment(qt, l)
            tri_n = sum(v * triangles(g, l) * md.q ** len(g) for g, v in graph_types(l).items() if triangles(g, l))
            cr2tri_n = sum(v * (len(g) + 2 * triangles(g, l)) * qt ** len(g) for g, v in graph_types(l).items())
            res_q = n * (a + 8 * k ** 3 / n ** 2 * tri_n)
            res_t = n * (b + 4 * k ** 3 / n ** 2 * cr2tri_n)
            xs.append(n)
            y_q.append(math.sqrt(n) * a)
            y_t.append(math.sqrt(n) * b)
            r_q.append(res_q)
            r_t.append(res_t)
            print(f"l={l} c={c} n={n} k={k} q={md.q:.8f} m={m:.10f} sqrt_n(m-M(q))={math.sqrt(n)*a:.6f} "
                  f"sqrt_n(m-M(qt))={math.sqrt(n)*b:.6f} n*res_q={res_q:.4f} n*res_t={res_t:.4f}")
        lim_q = -8 * c ** 3 * tri
        lim_t = -4 * c ** 3 * cr2tri
        print(f"l={l} c={c} limits: {lim_q:.6f} (q_n form)  {lim_t:.6f} (exp(-2k^2/n) form)")
        a0, a1 = ax[0][col], ax[1][col]
        a0.semilogx(xs, y_q, "o-", color=colour, ms=3.5, label=f"$q=q_n$, $k^2/n={c*c:g}$")
        a0.semilogx(xs, y_t, "s--", color=colour, ms=3.5, mfc="white", label=f"$q=\\tilde q$, $k^2/n={c*c:g}$")
        a0.axhline(lim_q, color=colour, lw=0.7, ls=":")
        a0.axhline(lim_t, color=colour, lw=0.7, ls=":")
        a1.semilogx(xs, r_q, "o-", color=colour, ms=3.5)
        a1.semilogx(xs, r_t, "s--", color=colour, ms=3.5, mfc="white")
    ax[0][col].set_title(f"({'ab'[col]}) $m_{{{2*l}}}$", fontsize=10)
    ax[1][col].set_title(f"({'cd'[col]}) remainder for $m_{{{2*l}}}$", fontsize=10)
    ax[1][col].set_xlabel("$n$")
ax[0][0].set_ylabel("$\\sqrt{n}\\,(m_{2l}-M_{2l}(q))$")
ax[1][0].set_ylabel("$n\\times$ remainder")
for a in ax.flat:
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
handles, labels = ax[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_correction.pdf"))
fig.savefig(os.path.join(out, "fig_correction.png"), dpi=150)
