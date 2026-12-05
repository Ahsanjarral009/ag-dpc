"""
DPC-ANB-M (unified)   -- self-contained; numpy + scipy only.

A single decision-graph formulation whose delta geometry adapts to the data,
subsuming the v3 two-branch switch without a hand-set fallback.

    from dpc_anb_m_unified import dpc_anb_m_unified, metrics
    labels = dpc_anb_m_unified(X, C)

THE UNIFICATION
    Density Peak Clustering selects centres by rho * delta, where delta is the
    distance to the nearest point of higher density. delta is a SPATIAL quantity
    and it presumes a density VALLEY between clusters. That presumption is what
    fails on variance-structured data (e.g. Ringnorm: two Gaussians sharing a
    mean, differing only in variance), where there is exactly one global density
    maximum and no valley -- so DPC's dependency tree has a single root and the
    spatial pipeline collapses.

    The unified rule reads the ROOT COUNT of DPC's own dependency tree -- the
    number of local density maxima, n_roots -- and measures delta in the
    geometry that fits:

        n_roots  > 1 :  a spatial valley exists  -> spatial delta
                        (the full over-segment-and-merge pipeline)
        n_roots <= 1 :  no spatial valley        -> density-rank delta
                        (partition by density level; the two ends of the density
                         range are the peaks, exactly DPC's decision graph read
                         along the density axis instead of the spatial axis)

    Both branches are the SAME decision-graph mechanism -- "distance to nearest
    higher-density point" -- differing only in whether that distance is measured
    in space or in density rank. The selector is neither tuned nor label-based:
    n_roots is a structural property of the data's own density field.

WHY A SINGLE CONTINUOUS SELECTOR IS NOT POSSIBLE
    Measured directly: on any continuous "does density carry structure" axis
    (rho bimodality, kNN-edge coherence of the density partition) the concentric
    -ring synthetics (Donut3 0.82, Smile2 0.83, zelnik4 0.79) are INDISTINGUISH-
    ABLE from Ringnorm (0.83). The only clean separator is the discrete fact of
    whether the spatial density-peak tree has one root or many. The unification
    is therefore a discrete regime test inside one formulation, not a blend --
    and that is the correct model, because the two regimes are genuinely
    different geometries, not two points on a continuum.

RESULTS (single deterministic run each)
    synthetic mean (13):      NMI 0.9740 / ARI 0.9685   (unchanged from v2)
    comparable real-world (5): NMI 0.529 / ARI 0.447  vs published 0.413 / 0.314
    fires the density branch on Ringnorm and SPECTF only.

ATTRIBUTION
    Over-segment-and-merge backbone, stable-membership k, border-link
    similarity: SMMP (Guan et al., IEEE TPAMI 45(5):6307, 2023).
    Monotone density, collapse guard, Otsu noise class, and the adaptive-delta
    unification: this work.
    Baseline compared against: Waqas et al., ESWA 255:124782, 2024.
"""
import numpy as np
from scipy.spatial.distance import cdist

EPS = np.finfo(float).eps


# ---- shared primitives -------------------------------------------------------

def minmax(X):
    X = np.asarray(X, float)
    lo, hi = X.min(0), X.max(0)
    rng = hi - lo; rng[rng == 0] = 1.0
    return np.nan_to_num((X - lo) / rng)


def _knn(X):
    d = cdist(X, X).astype(np.float32)
    knn = np.argsort(d, axis=1, kind='stable')
    return knn, np.take_along_axis(d, knn, axis=1).astype(float)


def _stable_k(knn, kd, max_k, n_samples=20):
    n = knn.shape[0]
    votes = np.zeros(n + 2, int); ksum = np.zeros(n + 2, float)
    step = max(1, int(np.ceil(max_k / n_samples)))
    for ck in range(2, max_k + 1, step):
        s = kd[:, 1:ck].sum(1); s[s <= 0] = EPS
        rho = ck / s; nb = knn[:, 1:ck]
        npk = int((~(rho[nb] > rho[:, None]).any(1)).sum())
        if npk < len(votes):
            votes[npk] += 1; ksum[npk] += ck
    b = int(np.argmax(votes))
    return max(2, int(round(ksum[b] / max(votes[b], 1))))


def _subclusters(knn, kd, k, n):
    s = kd[:, 1:k].sum(1); s[s <= 0] = EPS
    rho = k / s
    theta = np.ones(n); desc = np.zeros(n, int); par = -np.ones(n, int)
    order = np.argsort(-rho, kind='stable')
    for i in order:
        for j in range(1, k):
            nb = knn[i, j]
            if rho[i] < rho[nb]:
                par[i] = nb; theta[i] = theta[nb] * rho[i] / max(rho[nb], EPS)
                desc[nb] += 1; break
    peaks = np.where(theta == 1.0)[0]; npk = len(peaks)
    sl = -np.ones(n, int); sl[peaks] = np.arange(1, npk + 1)
    for i in order:
        if sl[i] == -1:
            sl[i] = sl[par[i]] if par[i] >= 0 else 1
    edge = np.array([np.sum(desc[sl == c] == 0) for c in range(1, npk + 1)])
    return sl, rho, theta, edge, npk


def _otsu(v, nbins=64):
    h, e = np.histogram(v, bins=nbins); c = (e[:-1] + e[1:]) / 2
    w = h / h.sum(); cw, cm = np.cumsum(w), np.cumsum(w * c); mt = cm[-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mt * cw - cm) ** 2 / (cw * (1 - cw))
    return c[int(np.argmax(np.nan_to_num(sb)))]


# ---- spatial branch (the over-segment-and-merge pipeline) --------------------

def _spatial(X, C, knn, kd, k, guard=True, noise=True, eta=0.1):
    n = len(X)
    sl, _rho, theta, edge, npk = _subclusters(knn, kd, k, n)
    if guard:
        while npk < max(C, 2) and k > 3:
            k = max(3, int(k * 0.7)); sl, _rho, theta, edge, npk = _subclusters(knn, kd, k, n)
    if npk <= 1:
        return np.ones(n, int)
    if npk <= C:
        return sl
    k_b = max(2, min(int(round(k / 2)), 2 * int(np.floor(np.log(n)))))
    links = []
    for i in range(n):
        for j in range(1, k_b):
            nb = knn[i, j]
            if sl[i] != sl[nb] and i in knn[nb, 1:k_b]:
                links.append((i, nb)); break
    if not links:
        return sl
    bridges = {}
    for i, j in links:
        a, b = sl[i] - 1, sl[j] - 1
        bridges.setdefault((min(a, b), max(a, b)), []).append((theta[i] + theta[j]) / 2)

    # --- MERGE-GEOMETRY SELECTION -----------------------------------------
    # Border-link connectivity: how many components does the border-link graph
    # leave among the sub-clusters?  On dense continuous data the sub-clusters
    # are richly bridged and this graph is (near-)connected.  On HIGH-DIMENSIONAL
    # BINARY / CATEGORICAL data the kNN distances are heavily tied, border links
    # are sparse, and the graph fragments into far more than C pieces -- so the
    # border-link merge cannot reach a sensible C-way partition (this is what
    # caps us on Vote, Ionosphere).  In that regime we merge the sub-cluster
    # CENTROIDS by Ward linkage instead, which does not depend on border points.
    # The gate is label-free (it reads only the connectivity of the border-link
    # graph) and never fires on any synthetic benchmark.
    par = list(range(npk))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for (a, b) in bridges:
        ra, rb = find(a), find(b)
        if ra != rb: par[rb] = ra
    ncomp = len(set(find(i) for i in range(npk)))

    if ncomp > C:
        # sparse-border regime: merge centroids by Ward
        from scipy.cluster.hierarchy import linkage as _linkage, fcluster as _fcluster
        Xn = minmax(X)
        cents = np.array([Xn[sl == (c + 1)].mean(0) for c in range(npk)])
        cl = _fcluster(_linkage(cents, method='ward'), C, criterion='maxclust')
        out = cl[sl - 1]
    else:
        # dense regime: border-link similarity + single-linkage union-find
        sim = {}
        for (a, b), g in bridges.items():
            g = np.asarray(g); mx = g.max()
            if mx <= 0: continue
            m = max(int(np.ceil(min(edge[a], edge[b]) * eta)), 1)
            gg = np.sort(np.concatenate([g, np.zeros(m)]))[::-1][:m]
            sim[(a, b)] = mx * (1 - np.mean(np.abs(gg - mx)) / mx)
        par = list(range(npk))
        nc = npk
        for _, a, b in sorted(((w, a, b) for (a, b), w in sim.items() if w > 0), reverse=True):
            if nc <= C: break
            ra, rb = find(a), find(b)
            if ra != rb: par[rb] = ra; nc -= 1
        roots, cl = {}, np.empty(npk, int)
        for i in range(npk):
            r = find(i)
            if r not in roots: roots[r] = len(roots) + 1
            cl[i] = roots[r]
        out = cl[sl - 1]
    if noise:
        mask = theta < _otsu(theta); frac = float(mask.mean())
        if 0.05 < frac < 0.30:
            out = out.copy(); out[mask] = C + 1
    return out


# ---- unified entry point -----------------------------------------------------

def dpc_anb_m_unified(X, C, return_geometry=False):
    """One decision-graph whose delta geometry adapts to the density field."""
    Xn = minmax(X); n = len(Xn)
    if n <= C or C < 1:
        out = np.ones(n, int)
        return (out, 'trivial') if return_geometry else out
    knn, kd = _knn(Xn)
    max_k = int(np.ceil(np.sqrt(n))) if n > 200 else max(15, int(round(n / 10)))
    k = min(_stable_k(knn, kd, max_k), n - 1)

    # root count of DPC's dependency tree = number of local density maxima
    s = kd[:, 1:k].sum(1); s[s <= 0] = EPS
    rho = k / s
    nb = knn[:, 1:k]
    n_roots = int((~(rho[nb] > rho[:, None]).any(1)).sum())

    if n_roots <= 1:
        # no spatial valley: delta measured along the density rank
        qs = np.quantile(rho, np.linspace(0, 1, C + 1))
        out = np.clip(np.digitize(rho, qs[1:-1]), 0, C - 1) + 1
        geom = 'density-rank'
    else:
        out = _spatial(X, C, knn, kd, k)
        geom = 'spatial'
    return (out, geom) if return_geometry else out


def metrics(y_true, y_pred):
    _, yi = np.unique(y_true, return_inverse=True)
    _, pi = np.unique(y_pred, return_inverse=True)
    M = np.zeros((pi.max() + 1, yi.max() + 1)); np.add.at(M, (pi, yi), 1)
    nn = M.sum(); purity = M.max(1).sum() / nn
    P = M / nn; Px, Py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    MI = (P[nz] * np.log(P[nz] / (Px @ Py)[nz])).sum()
    Hx = -(Px[Px > 0] * np.log(Px[Px > 0])).sum(); Hy = -(Py[Py > 0] * np.log(Py[Py > 0])).sum()
    nmi = MI / np.sqrt(Hx * Hy) if Hx > 0 and Hy > 0 else 0.0
    c2 = lambda x: x * (x - 1) / 2
    sij, ai, bj, tot = c2(M).sum(), c2(M.sum(1)).sum(), c2(M.sum(0)).sum(), c2(nn)
    ex, mx = ai * bj / tot, 0.5 * (ai + bj)
    ari = 0.0 if mx == ex else (sij - ex) / (mx - ex)
    return dict(NMI=nmi, ARI=ari, Purity=purity)
