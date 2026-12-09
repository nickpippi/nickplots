"""Statistical analysis: dimensionality reduction, group tests, correlation.
No UI dependency. Heavy functions run via run_async so the window doesn't freeze.

UMAP is a lazy import: the app works without it installed; it only fails if you
choose 'UMAP' without the package (the UI shows a friendly message)."""
from __future__ import annotations
import threading
import numpy as np
import pandas as pd


def _matrix(df: pd.DataFrame, cols: list[str]):
    X = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if X.shape[0] < 3:
        raise ValueError("Too few valid rows (after dropping NaN) for the reduction.")
    if X.shape[1] < 2:
        raise ValueError("Select at least 2 numeric columns.")
    return X


def compute_embedding(df, cols, method="PCA", n_components=2, perplexity=30):
    """Apply PCA / t-SNE / UMAP to the chosen columns and return (new_df, column_names).
    The new columns (PC1/PC2, tSNE1..., UMAP1...) are appended to the dataframe and are plottable."""
    from sklearn.preprocessing import StandardScaler
    X = _matrix(df, cols)
    idx = X.index
    Xs = StandardScaler().fit_transform(X.values)
    method = method.upper().replace("-", "")

    if method == "PCA":
        from sklearn.decomposition import PCA
        emb = PCA(n_components=n_components).fit_transform(Xs)
        prefix = "PC"
    elif method == "TSNE":
        from sklearn.manifold import TSNE
        perp = min(perplexity, max(5, len(Xs) - 1))
        emb = TSNE(n_components=n_components, perplexity=perp,
                   init="pca", random_state=0).fit_transform(Xs)
        prefix = "tSNE"
    elif method == "UMAP":
        try:
            import umap
        except ImportError:
            raise RuntimeError("UMAP is not installed. Run: pip install umap-learn")
        emb = umap.UMAP(n_components=n_components, random_state=0).fit_transform(Xs)
        prefix = "UMAP"
    else:
        raise ValueError(f"Unknown method: {method}")

    names = [f"{prefix}{i + 1}" for i in range(n_components)]
    out = df.copy()
    for i, name in enumerate(names):
        out[name] = np.nan
        out.loc[idx, name] = emb[:, i]
    return out, names


def group_test(df, value_col, group_col) -> str:
    """Welch t-test (2 groups) or one-way ANOVA (3+ groups)."""
    from scipy import stats
    parts = [(str(k), g[value_col].dropna().to_numpy(float))
             for k, g in df.groupby(group_col)]
    parts = [(n, v) for n, v in parts if len(v) > 1]
    if len(parts) < 2:
        return "Need at least 2 groups with more than 1 observation each."
    if len(parts) == 2:
        (n1, a), (n2, b) = parts
        t, p = stats.ttest_ind(a, b, equal_var=False)
        return (f"Welch t-test — {n1} (n={len(a)}) vs {n2} (n={len(b)})\n"
                f"t = {t:.4f}   p = {p:.4g}")
    f, p = stats.f_oneway(*[v for _, v in parts])
    return (f"One-way ANOVA — {len(parts)} groups ({', '.join(n for n, _ in parts)})\n"
            f"F = {f:.4f}   p = {p:.4g}")


def describe(df, cols) -> str:
    d = df[cols].apply(pd.to_numeric, errors="coerce").describe().round(4)
    return d.to_string()


def run_async(fn, on_done, on_error):
    """Run fn() in a daemon thread. on_done(result) / on_error(exc) are called back.
    The UI must re-enter the main thread with self.after(0, ...) inside those callbacks."""
    def worker():
        try:
            res = fn()
        except Exception as e:
            on_error(e)
            return
        on_done(res)
    threading.Thread(target=worker, daemon=True).start()


# ============================ extensions ============================ #
def fit_4pl(x, y):
    """Four-parameter logistic dose-response fit.
    y = d + (a-d)/(1+(x/c)**b). Returns params, IC50(=c), R² and a predictor function."""
    from scipy.optimize import curve_fit
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        raise ValueError("Too few points to fit 4PL (minimum 4).")

    def f(xx, a, b, c, d):
        return d + (a - d) / (1.0 + (xx / c) ** b)

    a0, d0 = y.max(), y.min()
    c0 = np.median(x[x > 0]) if np.any(x > 0) else 1.0
    p0 = [a0, 1.0, c0, d0]
    bounds = ([-np.inf, -np.inf, 1e-9, -np.inf], [np.inf, np.inf, np.inf, np.inf])
    popt, _ = curve_fit(f, x, y, p0=p0, bounds=bounds, maxfev=20000)
    yhat = f(x, *popt)
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return dict(a=popt[0], b=popt[1], c=popt[2], d=popt[3], ic50=popt[2], r2=r2,
                rss=float(ss_res), n=int(len(x)),      # for the curve-comparison F test
                predict=lambda xx: f(np.asarray(xx, float), *popt))


def describe_by_group(df, value_cols, group_col=None):
    """Descriptive statistics table (N, Mean, SD, SEM, Median, Min, Max).
    Per group if group_col is given, otherwise overall. Returns a display/export-ready DataFrame."""
    def stats_block(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        n = len(s)
        sd = s.std()
        return dict(N=n, Mean=round(s.mean(), 4), SD=round(sd, 4),
                    SEM=round(sd / np.sqrt(n), 4) if n else np.nan,
                    Median=round(s.median(), 4), Min=round(s.min(), 4), Max=round(s.max(), 4))
    rows = []
    if group_col:
        for g, sub in df.groupby(group_col):
            for col in value_cols:
                rows.append({"Group": str(g), "Variable": col, **stats_block(sub[col])})
    else:
        for col in value_cols:
            rows.append({"Variable": col, **stats_block(df[col])})
    return pd.DataFrame(rows)


def gating_coords(df, x_col, y_col, pos=None):
    """Numeric coordinates for gating. On a CATEGORICAL axis (strip/swarm/box... with a
    group on the axis) it uses the category's POSITION on the axis (0,1,2...), passed in
    `pos={'x':{label:position}, 'y':...}`. On a continuous axis it uses the column value.
    This makes gating work on any point plot, reproducibly (independent of the random
    jitter, which is only visual)."""
    pos = pos or {}

    def axis(col, key):
        m = pos.get(key)
        if m:
            return df[col].astype(str).map(m).to_numpy(dtype=float)
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

    return axis(x_col, "x"), axis(y_col, "y")


def assign_regions(df, x_col, y_col, gates, outside="(outside)", pos=None):
    """Series aligned to df.index with the name of the FIRST region (gate) whose polygon
    contains each point (list order = priority on overlap), or `outside` if none. Points
    without a numeric X/Y become NaN. Uses matplotlib.path."""
    from matplotlib.path import Path
    x, y = gating_coords(df, x_col, y_col, pos)
    pts = np.column_stack([x, y])
    valid = np.isfinite(x) & np.isfinite(y)
    res = np.array([outside] * len(df), dtype=object)
    assigned = np.zeros(len(df), bool)
    for i, g in enumerate(gates):
        poly = g.get("points") or []
        if len(poly) < 3:
            continue
        name = g.get("name") or f"R{i + 1}"
        inside = Path(np.asarray(poly, float)).contains_points(pts) & valid & ~assigned
        res[inside] = name
        assigned |= inside
    out = pd.Series(res, index=df.index, dtype=object)
    out[~valid] = np.nan
    return out


def gate_breakdown(df, x_col, y_col, gates, hue_col=None, pos=None):
    """Count observations per region (polygon), optionally per group (hue).
    Columns: Region | <one per group> | Total | Groups (number of groups present; >=2 = overlap)."""
    if not x_col or not y_col:
        raise ValueError("Set the X and Y columns of the plot first.")
    if not gates:
        raise ValueError("Add at least one region.")
    reg = assign_regions(df, x_col, y_col, gates, pos=pos)
    tmp = pd.DataFrame({"_reg": reg})
    if hue_col:
        tmp[hue_col] = df[hue_col].astype(str).to_numpy()
    tmp = tmp.dropna(subset=["_reg"])

    named = []
    for i, g in enumerate(gates):
        nm = g.get("name") or f"R{i + 1}"
        if nm not in named:
            named.append(nm)

    if hue_col:
        groups = sorted(tmp[hue_col].unique()) if not tmp.empty else []
        ct = pd.crosstab(tmp["_reg"], tmp[hue_col]) if not tmp.empty else pd.DataFrame()
        # ensure ALL named regions (even empty) and all group columns
        idx = list(named) + (["(outside)"] if "(outside)" in ct.index else [])
        ct = ct.reindex(index=idx, columns=groups, fill_value=0).fillna(0).astype(int)
        n_groups = (ct > 0).sum(axis=1)
        ct["Total"] = ct.sum(axis=1)
        ct["Groups"] = n_groups
        ct = ct.reset_index()
        return ct.rename(columns={"_reg": "Region", "index": "Region"})

    counts = tmp.groupby("_reg").size() if not tmp.empty else pd.Series(dtype=int)
    idx = list(named) + (["(outside)"] if "(outside)" in counts.index else [])
    out = counts.reindex(idx, fill_value=0).astype(int).rename("Total").reset_index()
    return out.rename(columns={"_reg": "Region", "index": "Region"})


def region_breakdown(df, x_col, y_col, lines, hue_col=None):
    """Split the X×Y plane by one or more threshold lines and count the observations in
    each region, optionally separated by group (hue).

    Each line is {x, y, angle}: it passes through (x,y) with `angle` degrees ON THE DATA
    SCALE (slope = tan(angle); 0=horizontal, 90=vertical). A point is 'below' if
    y < y0 + tan(angle)*(x - x0) (or 'left/right' for a vertical line). A point's region
    is the combination of the sides of all lines.

    Returns DataFrame: Region | <one per group> | Total | Groups. The 'Groups' column is
    the number of groups present there (>=2 indicates overlap). No hue: Region | Total."""
    if not x_col or not y_col:
        raise ValueError("Set the X and Y columns of the plot first.")
    if not lines:
        raise ValueError("Add at least one threshold line.")
    # extract X and Y by name (works even with X == Y, which would duplicate columns in df[[...]])
    xs = pd.to_numeric(df[x_col], errors="coerce")
    ys = pd.to_numeric(df[y_col], errors="coerce")
    mask = xs.notna() & ys.notna()
    if not mask.any():
        raise ValueError("No valid numeric data in X/Y.")
    X = xs[mask].to_numpy(float); Y = ys[mask].to_numpy(float)
    hue_vals = df.loc[mask, hue_col].astype(str).to_numpy() if hue_col else None

    sides = []
    for i, ln in enumerate(lines):
        ang = float(ln.get("angle", 0.0)) % 180.0
        x0 = float(ln.get("x", 0.0)); y0 = float(ln.get("y", 0.0))
        if abs(ang - 90.0) < 1e-9:
            s = np.where(X < x0, "left", "right")
        else:
            m = np.tan(np.deg2rad(ang))
            s = np.where(Y < y0 + m * (X - x0), "below", "above")
        sides.append((f"L{i + 1}", s))

    regions = [" · ".join(f"{nm} {s[j]}" for nm, s in sides) for j in range(len(X))]

    if hue_col:
        sub = pd.DataFrame({"_reg": regions, hue_col: hue_vals})
        ct = pd.crosstab(sub["_reg"], sub[hue_col])
        n_groups = (ct > 0).sum(axis=1)
        ct["Total"] = ct.sum(axis=1)
        ct["Groups"] = n_groups
        ct = ct.sort_values("Total", ascending=False).reset_index()
        return ct.rename(columns={"_reg": "Region"})
    out = (pd.Series(regions).value_counts().rename("Total")
           .rename_axis("Region").reset_index())
    return out


def _poly_area(poly):
    if len(poly) < 3:
        return 0.0
    s = 0.0
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]; x2, y2 = poly[(k + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _clip_halfplane(poly, a, b, c, neg, eps=1e-9):
    """Clip a convex polygon by the half-plane a*x+b*y+c <=0 (neg) or >=0."""
    def f(p):
        return a * p[0] + b * p[1] + c

    def _inter(p, q, fp, fq):
        d = fp - fq
        if abs(d) < 1e-15:
            return q
        t = fp / d
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))

    out = []
    n = len(poly)
    for k in range(n):
        cur = poly[k]; prv = poly[k - 1]
        fc = f(cur); fp = f(prv)
        ci = (fc <= eps) if neg else (fc >= -eps)
        pi = (fp <= eps) if neg else (fp >= -eps)
        if ci:
            if not pi:
                out.append(_inter(prv, cur, fp, fc))
            out.append(cur)
        elif pi:
            out.append(_inter(prv, cur, fp, fc))
    return out


def merge_gates_geometric(gates):
    """Geometrically merge regions with the SAME name into a single polygon, erasing the
    inner edges. Regions with different names stay intact. Same name in disconnected
    pieces becomes several polygons (with the same name)."""
    try:
        from shapely.geometry import Polygon as SPoly
        from shapely.ops import unary_union
    except ImportError:
        raise RuntimeError("Geometric merge needs shapely. Install: pip install shapely")
    from collections import OrderedDict
    groups = OrderedDict()
    for g in gates or []:
        groups.setdefault(g.get("name") or "R", []).append(g)

    out = []
    for name, gs in groups.items():
        if len(gs) == 1:
            out.append(gs[0])
            continue
        polys = []
        for g in gs:
            pts = g.get("points") or []
            if len(pts) >= 3:
                p = SPoly([(float(a), float(b)) for a, b in pts])
                if not p.is_valid:
                    p = p.buffer(0)
                polys.append(p)
        if not polys:
            out.extend(gs)
            continue
        u = unary_union(polys).simplify(0)          # simplify(0) removes collinear vertices
        color = gs[0].get("color") or "#e23b3b"
        geoms = list(u.geoms) if u.geom_type == "MultiPolygon" else [u]
        for geom in geoms:
            ext = list(geom.exterior.coords)[:-1]   # drop the closing (duplicate) point
            if len(ext) >= 3:
                out.append(dict(name=name, color=color,
                                points=[[round(x, 4), round(y, 4)] for x, y in ext]))
    return out


def merge_gates_geometric_available():
    try:
        import shapely  # noqa
        return True
    except ImportError:
        return False


def cells_from_lines(lines, xlim, ylim):
    """Build the polygonal cells formed by the lines inside the plot box. Each line splits
    the existing cells into two half-planes. Returns a list of {name, color, points} — the
    name follows the line-analysis convention (e.g. 'L1 above · L2 right'), ready to become
    named regions (gates)."""
    import math
    x0, x1 = float(xlim[0]), float(xlim[1]); y0, y1 = float(ylim[0]), float(ylim[1])
    if x1 < x0: x0, x1 = x1, x0
    if y1 < y0: y0, y1 = y1, y0
    rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    cells = [(rect, [])]

    for i, ln in enumerate(lines):
        ang = float(ln.get("angle", 0.0)) % 180.0
        ax = float(ln.get("x", 0.0)); ay = float(ln.get("y", 0.0))
        if abs(ang - 90.0) < 1e-9:
            a, b, c = 1.0, 0.0, -ax; lo, hi = "left", "right"       # x - ax
        else:
            m = math.tan(math.radians(ang))
            a, b, c = -m, 1.0, -(ay - m * ax); lo, hi = "below", "above"  # y - m*x - (...)
        nxt = []
        for poly, labs in cells:
            neg = _clip_halfplane(poly, a, b, c, True)
            pos = _clip_halfplane(poly, a, b, c, False)
            if _poly_area(neg) > 1e-12:
                nxt.append((neg, labs + [f"L{i + 1} {lo}"]))
            if _poly_area(pos) > 1e-12:
                nxt.append((pos, labs + [f"L{i + 1} {hi}"]))
        if nxt:
            cells = nxt

    palette = ["#e23b3b", "#2a7de1", "#27b85e", "#e6a33b", "#9b51e0",
               "#1ab6c4", "#d94f9a", "#7a8a3a"]
    out = []
    for k, (poly, labs) in enumerate(cells):
        out.append(dict(name=" · ".join(labs) if labs else "(all)",
                        color=palette[k % len(palette)],
                        points=[[round(px, 4), round(py, 4)] for px, py in poly]))
    return out


def rank_separating_pairs(df, group_col, value_cols=None, sample_cap=400):
    """For EACH pair of numeric columns, measure how well that pair separates the groups
    of `group_col`. Rank from the pair that best splits the groups to the worst.

    Two readings, because 'separate' has no single definition:
      - Silhouette: geometric separation of the groups in the standardized 2D plane
        (what you SEE in a scatter; -1 to 1, higher = more separated). It is the sort key,
        matching the intent 'which pair shows the groups split apart'.
      - Bal. LDA acc.: BALANCED accuracy of a cross-validated LDA — the classification
        reading ('this pair classifies the group with X%'). Balanced so it isn't fooled
        by unbalanced groups.

    Honest limits: both assume ~linear/convex separation on the standardized axes. A pair
    with a curved boundary may separate well and still score low here."""
    from itertools import combinations
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import cross_val_score, StratifiedKFold

    if not group_col or group_col not in df.columns:
        raise ValueError("Choose the categorical group column.")

    if not value_cols:
        value_cols = list(df.columns)
    num = []
    for c in value_cols:
        if c == group_col:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() >= 3:
            num.append(c)
    if len(num) < 2:
        raise ValueError("Need at least 2 valid numeric columns.")

    rows = []
    for a, b in combinations(num, 2):
        sub = df[[a, b, group_col]].copy()
        sub[a] = pd.to_numeric(sub[a], errors="coerce")
        sub[b] = pd.to_numeric(sub[b], errors="coerce")
        sub = sub.dropna()
        y = sub[group_col].astype(str).to_numpy()
        labels, counts = np.unique(y, return_counts=True)
        # silhouette requires 2 <= number of labels <= n-1
        if len(labels) < 2 or sub.shape[0] < len(labels) + 2:
            continue
        X = StandardScaler().fit_transform(sub[[a, b]].to_numpy(float))

        try:
            ss = float(silhouette_score(
                X, y, sample_size=(sample_cap if len(y) > sample_cap else None),
                random_state=0))
        except Exception:
            ss = float("nan")

        acc = float("nan"); acc_lo = acc_hi = float("nan")
        if counts.min() >= 2:
            try:
                k = int(min(5, counts.min()))
                scores = []
                for rep in range(5):                       # repeated CV -> honest CI
                    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=rep)
                    scores.extend(cross_val_score(LinearDiscriminantAnalysis(), X, y,
                                                  cv=cv, scoring="balanced_accuracy"))
                sc = np.asarray(scores, float)
                acc = float(sc.mean())
                acc_lo = float(np.percentile(sc, 2.5)); acc_hi = float(np.percentile(sc, 97.5))
            except Exception:
                pass

        rows.append((a, b, ss, acc, acc_lo, acc_hi, int(sub.shape[0])))

    if not rows:
        raise ValueError("No evaluable pair (insufficient groups after dropping NaN).")

    # sort by silhouette desc; NaN goes to the end
    rows.sort(key=lambda r: (r[2] if r[2] == r[2] else -1e9), reverse=True)
    def _ci(lo, hi):
        return "—" if (lo != lo or hi != hi) else f"{lo:.2f}–{hi:.2f}"
    data = [(a, b, round(ss, 4) if ss == ss else float("nan"),
             round(ac, 4) if ac == ac else float("nan"), _ci(lo, hi), n)
            for (a, b, ss, ac, lo, hi, n) in rows]
    out = pd.DataFrame(data, columns=["Var X", "Var Y", "Silhouette",
                                      "Bal. LDA acc.", "Acc CI95", "N"])
    return out


def pairwise_sig(df, value_col, group_col, alpha=0.05):
    """Welch t-tests between all pairs of groups, corrected by Holm.
    Returns a list [(g1, g2, corrected_p, stars)] of the significant pairs only."""
    from scipy import stats
    from itertools import combinations
    groups = [(str(k), pd.to_numeric(v[value_col], errors="coerce").dropna().values)
              for k, v in df.groupby(group_col)]
    groups = [(n, v) for n, v in groups if len(v) > 1]
    pairs = list(combinations(groups, 2))
    if not pairs:
        return []
    raw = []
    for (n1, a), (n2, b) in pairs:
        _, p = stats.ttest_ind(a, b, equal_var=False)
        raw.append([n1, n2, p])
    # Holm correction
    order = sorted(range(len(raw)), key=lambda i: raw[i][2])
    m = len(raw)
    out = []
    for rank, idx in enumerate(order):
        p_adj = min(1.0, raw[idx][2] * (m - rank))
        raw[idx].append(p_adj)
    for n1, n2, p, p_adj in raw:
        if p_adj <= alpha:
            stars = "***" if p_adj < 1e-3 else "**" if p_adj < 1e-2 else "*"
            out.append((n1, n2, p_adj, stars))
    return out


# ============================ diversity (Shannon) ============================
def _shannon_H(counts):
    c = np.asarray([x for x in counts if x > 0], float)
    if c.sum() <= 0:
        return 0.0, 0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum()), int(len(c))     # H in nats, richness S


def shannon_breakdown(df, group_col, region_series=None):
    """Shannon (diversity) index of the EXPERIMENTAL GROUPS of `group_col`.
    With `region_series`: one row per region (gating), showing the count of each group
    INSIDE the region + the Shannon of that composition. Without regions: the overall
    composition. H in nats; J = Pielou (H/ln S), 0..1; Richness = number of groups present."""
    if not group_col or group_col not in df.columns:
        raise ValueError("Choose the group column (categorical).")
    g = df[group_col].astype(str)
    groups = sorted(g.unique())                       # one column per experimental group

    def row(label, gg):
        vc = gg.value_counts()
        counts = [int(vc.get(k, 0)) for k in groups]
        H, S = _shannon_H(counts)
        J = H / np.log(S) if S > 1 else 0.0
        return [label] + counts + [int(sum(counts)), int(S), round(H, 4) or 0.0, round(J, 4) or 0.0]

    cols = ["Region"] + groups + ["n", "Richness", "H (Shannon)", "J (Pielou)"]
    rows = []
    if region_series is not None:
        reg = pd.Series(np.asarray(region_series, dtype=object), index=df.index)
        for r in sorted(pd.unique(reg[reg.notna()]), key=lambda v: str(v)):
            rows.append(row(str(r), g[reg == r]))
    rows.append(row("— Overall —", g))
    return pd.DataFrame(rows, columns=cols)


def shannon_occupancy(df, group_col, region_series):
    """RELATIVE Shannon: for each GROUP/treatment, the diversity of the REGIONS it occupies.
    Occupying many regions evenly -> high H; concentrating in few -> low H. '(outside)' is
    not a region, so it is excluded. Richness = number of regions occupied by the group."""
    if region_series is None:
        raise ValueError("This view needs regions (gating) + X/Y axes.")
    if not group_col or group_col not in df.columns:
        raise ValueError("Choose the group column (categorical).")
    g = df[group_col].astype(str)
    reg = pd.Series(np.asarray(region_series, dtype=object), index=df.index).astype(str)
    keep = reg != "(outside)"
    g, reg = g[keep], reg[keep]
    regions = sorted(reg.unique())
    groups = sorted(g.unique())
    if not regions:
        raise ValueError("No observation inside regions.")
    ct = pd.crosstab(g, reg).reindex(index=groups, columns=regions, fill_value=0)

    rows = []
    for grp in groups:
        counts = [int(ct.loc[grp, r]) for r in regions]
        H, S = _shannon_H(counts)
        J = H / np.log(S) if S > 1 else 0.0
        rows.append([grp] + counts + [int(sum(counts)), int(S), round(H, 4) or 0.0, round(J, 4) or 0.0])
    cols = ["Treatment"] + regions + ["n", "Regions occ.", "H (Shannon)", "J (Pielou)"]
    return pd.DataFrame(rows, columns=cols)


# ===================== robust comparison statistics ======================
def bh_correct(pvals):
    """Benjamini-Hochberg: p-values -> q-values (FDR). Keeps the input order."""
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        q[i] = prev
    return np.clip(q, 0.0, 1.0)


def _cap(a, n=2000, seed=0):
    a = np.asarray(a, float)
    if len(a) <= n:
        return a
    return a[np.random.default_rng(seed).choice(len(a), n, replace=False)]


def _cliffs_delta(a, b):
    from scipy.stats import mannwhitneyu
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return float("nan")
    try:
        U = float(mannwhitneyu(a, b, alternative="two-sided").statistic)  # #(a>b)+0.5*ties
    except Exception:
        return float("nan")
    return 2.0 * U / (na * nb) - 1.0


def _hedges_g(a, b):
    na, nb = len(a), len(b)
    if na + nb <= 2:
        return float("nan")
    sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
    sp = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2))
    if not np.isfinite(sp) or sp == 0:
        return float("nan")
    d = (np.mean(a) - np.mean(b)) / sp
    J = 1 - 3 / (4 * (na + nb) - 9)
    return d * J


def _boot_ci(fn, a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = _cap(a), _cap(b)
    out = np.empty(n)
    for i in range(n):
        out[i] = fn(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
    out = out[np.isfinite(out)]
    if len(out) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _mag(v, cuts, names):
    v = abs(v)
    for c, nm in zip(cuts, names):
        if v < c:
            return nm
    return names[-1]


def robust_compare(df, value_col, group_col):
    """Rigorous group comparison: checks normality, gives both the non-parametric AND the
    parametric test, effect size WITH CI95 (bootstrap), and — for 3+ groups — pairwise
    with Benjamini-Hochberg correction. Returns display-ready text."""
    from scipy import stats as st
    from itertools import combinations
    if not value_col or not group_col:
        raise ValueError("Choose the value column and the group column.")
    d = df[[value_col, group_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    d[group_col] = d[group_col].astype(str)
    arrs = {g: sub[value_col].to_numpy(float) for g, sub in d.groupby(group_col)}
    arrs = {g: a for g, a in arrs.items() if len(a) >= 2}
    groups = list(arrs.keys())
    if len(groups) < 2:
        raise ValueError("Need at least 2 groups with n>=2 after dropping blanks.")

    L = []
    L.append("n per group: " + ", ".join(f"{g}={len(a)}" for g, a in arrs.items()))
    norm = {}
    for g, a in arrs.items():
        norm[g] = float(st.shapiro(a).pvalue) if 3 <= len(a) <= 5000 else float("nan")
    shown = [f"{g}={norm[g]:.2g}" for g in groups if norm[g] == norm[g]]
    if shown:
        L.append("Normality (Shapiro p): " + ", ".join(shown))
    n_ok = all((p > 0.05) for p in norm.values() if p == p) and len(shown) > 0
    L.append("-> " + ("looks normal" if n_ok else "NON-normal distribution -> prefer the non-parametric"))
    L.append("")

    dmag = ([0.147, 0.33, 0.474], ["negligible", "small", "medium", "large"])
    gmag = ([0.2, 0.5, 0.8], ["negligible", "small", "medium", "large"])

    if len(groups) == 2:
        a, b = arrs[groups[0]], arrs[groups[1]]
        L.append(f"Comparing: {groups[0]}  vs  {groups[1]}")
        U, pmw = st.mannwhitneyu(a, b, alternative="two-sided")
        delta = _cliffs_delta(a, b); dlo, dhi = _boot_ci(_cliffs_delta, a, b)
        L.append(f"[Non-parametric] Mann-Whitney U={U:.0f}  p={pmw:.3g}")
        L.append(f"   Cliff's δ = {delta:+.3f}  CI95[{dlo:+.3f}, {dhi:+.3f}]  ({_mag(delta, *dmag)})")
        t, pt = st.ttest_ind(a, b, equal_var=False)
        gg = _hedges_g(a, b); glo, ghi = _boot_ci(_hedges_g, a, b)
        L.append(f"[Parametric] Welch t={t:.3g}  p={pt:.3g}")
        L.append(f"   Hedges g = {gg:+.3f}  CI95[{glo:+.3f}, {ghi:+.3f}]  ({_mag(gg, *gmag)})")
        L.append("")
        L.append("Recommended: " + ("Mann-Whitney + Cliff's δ" if not n_ok
                                     else "either — report the effect with CI, not just the p"))
    else:
        H, pk = st.kruskal(*arrs.values())
        N = sum(len(a) for a in arrs.values()); k = len(groups)
        eps2 = (H - k + 1) / (N - k) if N > k else float("nan")
        L.append(f"[Omnibus] Kruskal-Wallis H={H:.3g}  p={pk:.3g}  ε²={eps2:.3f}")
        try:
            f, pf = st.f_oneway(*arrs.values())
            L.append(f"[Parametric omnibus] ANOVA F={f:.3g}  p={pf:.3g}")
        except Exception:
            pass
        L.append("")
        L.append("Pairs — Mann-Whitney, q = corrected p (Benjamini-Hochberg):")
        pairs, praw = [], []
        for ga, gb in combinations(groups, 2):
            U, pp = st.mannwhitneyu(arrs[ga], arrs[gb], alternative="two-sided")
            pairs.append((ga, gb, pp, _cliffs_delta(arrs[ga], arrs[gb]))); praw.append(pp)
        qs = bh_correct(praw)
        for (ga, gb, pp, dl), qq in zip(pairs, qs):
            star = "*" if qq < 0.05 else " "
            L.append(f"  {ga} vs {gb}:  p={pp:.3g}  q={qq:.3g} {star}  δ={dl:+.2f} ({_mag(dl, *dmag)})")
        L.append("")
        L.append("* q<0.05 after correction. ε² and δ are effect sizes (independent of n).")

    L.append("")
    L.append("Note: each row counts as 1 independent observation. If the cells come from")
    L.append("wells/replicates, aggregate by replicate first (avoids pseudo-replication).")
    return "\n".join(L)


# =========================== aggregation (anti pseudo-replication) ============ #
def aggregate_by(df, group_cols, method="mean"):
    """Collapse rows to one row per group (mean/median/sum/count of every numeric
    column). Non-numeric columns that are constant within a group are carried over
    (first value). This is the fix for pseudo-replication: aggregate cells to their
    replicate/track BEFORE testing, so n = number of replicates, not of cells."""
    group_cols = [c for c in (group_cols or []) if c in df.columns]
    if not group_cols:
        raise ValueError("Choose at least one column to group by.")
    if method not in ("mean", "median", "sum", "count"):
        raise ValueError(f"Unknown aggregation: {method}")
    g = df.groupby(group_cols, dropna=False)
    num = [c for c in df.select_dtypes("number").columns if c not in group_cols]
    res = getattr(g[num], method)() if num else pd.DataFrame(index=g.size().index)
    obj = [c for c in df.columns if c not in group_cols and c not in num]
    if obj:                                   # carry group-constant text columns
        res = res.join(g[obj].first())
    res["n_obs"] = g.size()                   # how many rows collapsed into each group
    return res.reset_index()


# =============================== Kaplan-Meier ================================= #
def _event_mask(series, event_values):
    """1 = event, 0 = censored. If event_values given, event = value in that set.
    Otherwise: numeric column -> event where value != 0; text -> event where non-empty."""
    if event_values:
        want = {str(v) for v in event_values}
        return series.astype(str).isin(want).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) != 0).to_numpy()
    return series.notna().to_numpy() & (series.astype(str).str.strip() != "").to_numpy()


def _km_one(time, event):
    """Kaplan-Meier estimate for one group. Returns (t, S) as step arrays starting at
    (0, 1), plus the censoring times."""
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    ok = np.isfinite(t)
    t, e = t[ok], e[ok]
    order = np.argsort(t)
    t, e = t[order], e[order]
    times, surv = [0.0], [1.0]
    s = 1.0
    for ut in np.unique(t[e]):                # only event times drop the curve
        at_risk = int(np.sum(t >= ut))
        d = int(np.sum((t == ut) & e))
        if at_risk > 0:
            s *= (1 - d / at_risk)
        times.append(float(ut)); surv.append(s)
    cens = t[~e]
    return np.array(times), np.array(surv), cens


def km_curves(df, time_col, event_col, event_values=None, group_col=None):
    """Kaplan-Meier survival curves (+ log-rank when grouped). Returns
    (curves, logrank) where curves = {group: (t, S, censor_times)} and logrank =
    {chi2, df, p} or None. group=None key when no grouping."""
    d = df[[c for c in [time_col, event_col, group_col] if c]].copy()
    d[time_col] = pd.to_numeric(d[time_col], errors="coerce")
    d = d.dropna(subset=[time_col])
    ev = _event_mask(d[event_col], event_values) if event_col else np.ones(len(d), bool)
    curves = {}
    if group_col:
        tt = d[time_col].to_numpy()
        gg = d[group_col].astype(str).to_numpy()
        for name in pd.unique(gg):
            sel = gg == name
            curves[str(name)] = _km_one(tt[sel], ev[sel])
        lr = logrank_test(tt, ev, gg)
    else:
        curves[None] = _km_one(d[time_col].to_numpy(), ev)
        lr = None
    return curves, lr


def logrank_test(time, event, group):
    """Multi-group log-rank test. time/event/group are parallel arrays (event bool).
    Returns {chi2, df, p} using the multivariate hypergeometric covariance."""
    from scipy.stats import chi2 as _chi2
    t = np.asarray(time, float); e = np.asarray(event, bool); g = np.asarray(group)
    ok = np.isfinite(t)
    t, e, g = t[ok], e[ok], g[ok]
    groups = list(pd.unique(g))
    k = len(groups)
    if k < 2:
        return None
    O = np.zeros(k); E = np.zeros(k); V = np.zeros((k, k))
    for ut in np.unique(t[e]):
        atrisk = t >= ut
        N = int(atrisk.sum())
        if N == 0:
            continue
        d = int(((t == ut) & e).sum())
        n = np.array([int((atrisk & (g == name)).sum()) for name in groups], float)
        dg = np.array([int(((t == ut) & e & (g == name)).sum()) for name in groups], float)
        O += dg
        E += d * n / N
        if N > 1:
            factor = d * (N - d) / (N - 1)
            for a in range(k):
                for b in range(k):
                    kron = 1.0 if a == b else 0.0
                    V[a, b] += factor * (n[a] / N) * (kron - n[b] / N)
    diff = (O - E)[:-1]                        # drop one group (rank deficiency)
    Vred = V[:-1, :-1]
    try:
        chi2 = float(diff @ np.linalg.solve(Vred, diff))
    except np.linalg.LinAlgError:
        chi2 = float(diff @ np.linalg.pinv(Vred) @ diff)
    dfree = k - 1
    return dict(chi2=chi2, df=dfree, p=float(_chi2.sf(chi2, dfree)),
                observed={str(groups[i]): float(O[i]) for i in range(k)},
                expected={str(groups[i]): float(E[i]) for i in range(k)})


# ================================== MSD ====================================== #
def msd_by_track(df, track_col, x_col, y_col, time_col=None, group_col=None, max_lag=None):
    """Mean squared displacement averaged across tracks, per group.
    Returns {group: (lags, msd, n_tracks)}. group=None key when ungrouped.
    Each track is ordered by time_col (or row order), then MSD(tau) = mean over the
    track of |r(i+tau)-r(i)|^2; the per-track curves are averaged within each group."""
    d = df.copy()
    d[x_col] = pd.to_numeric(d[x_col], errors="coerce")
    d[y_col] = pd.to_numeric(d[y_col], errors="coerce")

    def track_msd(sub):
        if time_col:
            sub = sub.sort_values(time_col)
        xy = sub[[x_col, y_col]].dropna().to_numpy(float)
        m = len(xy)
        if m < 2:
            return None
        top = min(max_lag or (m - 1), m - 1)
        out = np.full(top + 1, np.nan)
        out[0] = 0.0                          # MSD(0)=0; keeps the lag-0 column non-empty
        for lag in range(1, top + 1):
            disp = xy[lag:] - xy[:-lag]
            out[lag] = np.mean(np.sum(disp * disp, axis=1))
        return out

    def group_curve(gdf):
        per = [track_msd(sub) for _, sub in gdf.groupby(track_col)]
        per = [c for c in per if c is not None]
        if not per:
            return None
        L = max(len(c) for c in per)
        M = np.full((len(per), L), np.nan)
        for i, c in enumerate(per):
            M[i, :len(c)] = c
        msd = np.nanmean(M, axis=0)
        lags = np.arange(L)
        return lags[1:], msd[1:], len(per)         # drop lag 0 (MSD=0)

    curves = {}
    if group_col:
        for name, gdf in d.groupby(group_col, dropna=False):
            c = group_curve(gdf)
            if c is not None:
                curves[str(name)] = c
    else:
        c = group_curve(d)
        if c is not None:
            curves[None] = c
    return curves


# ====================== contingency (composition) test ======================= #
def contingency_test(df, row_col, col_col):
    """Chi-square test of independence for two categorical columns (+ Fisher exact for
    2x2). Returns display-ready text plus the count table."""
    from scipy.stats import chi2_contingency, fisher_exact
    if not row_col or not col_col:
        raise ValueError("Choose two categorical columns.")
    ct = pd.crosstab(df[row_col].astype(str), df[col_col].astype(str))
    if ct.size == 0 or ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError("Need at least 2x2 non-empty categories.")
    chi2, p, dof, exp = chi2_contingency(ct)
    n = int(ct.to_numpy().sum())
    # Cramer's V effect size
    v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))) if n and min(ct.shape) > 1 else float("nan")
    low_exp = int((exp < 5).sum())
    lines = [f"Contingency: {row_col} x {col_col}   (n={n})",
             f"Chi-square = {chi2:.3f}, df={dof}, p = {p:.3g}",
             f"Cramer's V = {v:.3f}"]
    if ct.shape == (2, 2):
        odds, pf = fisher_exact(ct.to_numpy())
        lines.append(f"Fisher exact (2x2): OR = {odds:.3g}, p = {pf:.3g}")
    if low_exp:
        lines.append(f"Warning: {low_exp} cell(s) with expected count < 5 "
                     f"(chi-square approximation weak; prefer Fisher).")
    return dict(text="\n".join(lines), columns=["", *ct.columns.tolist()],
                rows=[[idx, *map(int, row)] for idx, row in zip(ct.index, ct.to_numpy())])


# ===================== ready-to-paste methods sentence ======================= #
def methods_sentence(df, value_col, group_col):
    """One-paragraph statistics sentence for a figure legend / methods section,
    with test name, n per group, effect size + CI and p — computed the same robust way
    as robust_compare (non-parametric)."""
    from scipy import stats as st
    d = df[[value_col, group_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    d[group_col] = d[group_col].astype(str)
    groups = {g: sub[value_col].to_numpy(float) for g, sub in d.groupby(group_col)}
    groups = {g: v for g, v in groups.items() if len(v)}
    names = list(groups)
    if len(names) < 2:
        return "Need at least two non-empty groups."
    ns = ", ".join(f"{g}: n={len(v)}" for g, v in groups.items())
    if len(names) == 2:
        a, b = groups[names[0]], groups[names[1]]
        U, p = st.mannwhitneyu(a, b, alternative="two-sided")
        delta = _cliffs_delta(a, b)
        lo, hi = _boot_ci(_cliffs_delta, a, b)
        return (f"{value_col} was compared between {names[0]} and {names[1]} "
                f"({ns}) with a two-sided Mann-Whitney U test "
                f"(U={U:.0f}, p={p:.3g}); effect size Cliff's delta = {delta:.2f} "
                f"[95% CI {lo:.2f}, {hi:.2f}].")
    H, p = st.kruskal(*groups.values())
    pw = pairwise_sig(d, value_col, group_col)
    npairs = f"; {len(pw)} pairwise comparison(s), Holm-corrected" if pw else ""
    return (f"{value_col} was compared across {len(names)} groups ({ns}) with a "
            f"Kruskal-Wallis test (H={H:.2f}, df={len(names)-1}, p={p:.3g}){npairs}.")


# ============================ statistical rigor =============================== #
def _design(series):
    """Dummy-coded (drop-first) indicator matrix for one categorical factor."""
    s = series.astype(str).to_numpy()
    cats = sorted(pd.unique(s))
    if len(cats) < 2:
        return np.empty((len(s), 0)), cats
    return np.column_stack([(s == c).astype(float) for c in cats[1:]]), cats


def _rss(X, y):
    """Residual sum of squares and rank of the design matrix (with intercept)."""
    X = np.column_stack([np.ones(len(y)), X]) if X.size else np.ones((len(y), 1))
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(resid @ resid), int(rank)


def two_way_anova(df, value_col, factor_a, factor_b):
    """Two-way ANOVA with interaction (Type II sums of squares, via model
    comparison). Handles unbalanced designs. Returns display-ready text."""
    from scipy.stats import f as fdist
    d = df[[value_col, factor_a, factor_b]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    if len(d) < 4:
        raise ValueError("Too few complete rows for a two-way ANOVA.")
    y = d[value_col].to_numpy(float)
    A, ca = _design(d[factor_a])
    B, cb = _design(d[factor_b])
    if A.shape[1] == 0 or B.shape[1] == 0:
        raise ValueError("Each factor needs at least 2 levels.")
    AB = np.column_stack([A[:, i] * B[:, j]
                          for i in range(A.shape[1]) for j in range(B.shape[1])])
    rss_ab, rk_ab = _rss(np.column_stack([A, B, AB]), y)      # full model
    rss_add, rk_add = _rss(np.column_stack([A, B]), y)        # A + B
    rss_a, rk_a = _rss(A, y)
    rss_b, rk_b = _rss(B, y)
    n = len(y)
    df_err = n - rk_ab
    if df_err <= 0:
        raise ValueError("Not enough replication to estimate the error (add replicates).")
    mse = rss_ab / df_err

    def term(ss, ddf, name):
        if ddf <= 0 or mse <= 0:
            return f"{name:<28} (not estimable)"
        F = (ss / ddf) / mse
        p = float(fdist.sf(F, ddf, df_err))
        eta = ss / (ss + rss_ab)                    # partial eta^2: effect vs its residual
        return (f"{name:<28} SS={ss:>10.4g}  df={ddf:<3d} F={F:>8.3f}  p={p:.3g}"
                f"  eta2p={eta:.3f}")

    lines = [f"Two-way ANOVA on {value_col}   (n={n})",
             f"Factors: {factor_a} ({len(ca)} levels) x {factor_b} ({len(cb)} levels)",
             "",
             term(rss_b - rss_add, rk_add - rk_b, factor_a),          # SS(A|B)
             term(rss_a - rss_add, rk_add - rk_a, factor_b),          # SS(B|A)
             term(rss_add - rss_ab, rk_ab - rk_add, f"{factor_a} x {factor_b}"),
             f"{'Residual':<28} SS={rss_ab:>10.4g}  df={df_err:<3d} MS={mse:.4g}",
             "",
             "Type II SS. eta2p = partial eta squared (effect size, independent of n):",
             "~0.01 small, ~0.06 medium, ~0.14 large. A significant interaction means",
             "the effect of one factor depends on the other - read main effects with care."]
    return "\n".join(lines)


def rm_anova(df, value_col, within_col, subject_col):
    """One-way repeated-measures ANOVA (within-subject) + Friedman as the
    non-parametric alternative. Uses only subjects with complete data."""
    from scipy.stats import f as fdist, friedmanchisquare
    d = df[[value_col, within_col, subject_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    wide = d.pivot_table(index=subject_col, columns=within_col,
                         values=value_col, aggfunc="mean")
    wide = wide.dropna()                       # complete cases only
    n, k = wide.shape
    if n < 2 or k < 2:
        raise ValueError("Need >=2 subjects with complete data and >=2 conditions.")
    Y = wide.to_numpy(float)
    grand = Y.mean()
    ss_cond = n * np.sum((Y.mean(axis=0) - grand) ** 2)
    ss_subj = k * np.sum((Y.mean(axis=1) - grand) ** 2)
    ss_tot = np.sum((Y - grand) ** 2)
    ss_err = ss_tot - ss_cond - ss_subj
    df_c, df_e = k - 1, (k - 1) * (n - 1)
    F = (ss_cond / df_c) / (ss_err / df_e) if ss_err > 0 and df_e > 0 else float("nan")
    p = float(fdist.sf(F, df_c, df_e)) if np.isfinite(F) else float("nan")
    # non-parametric partner: Friedman needs 3+ conditions; with exactly 2 the
    # correct paired test is Wilcoxon signed-rank (pre/post is the common case).
    if k >= 3:
        chi, pf = friedmanchisquare(*[Y[:, j] for j in range(k)])
        np_line = f"Friedman (non-parametric): chi2 = {chi:.3f}, p = {pf:.3g}"
    else:
        from scipy.stats import wilcoxon
        try:
            w, pf = wilcoxon(Y[:, 0], Y[:, 1])
            np_line = f"Wilcoxon signed-rank (non-parametric): W = {w:.3f}, p = {pf:.3g}"
        except Exception as e:
            np_line = f"Wilcoxon signed-rank: not computable ({e})"
    return "\n".join([
        f"Repeated-measures ANOVA on {value_col}",
        f"Within: {within_col} ({k} conditions) | Subjects: {n} complete",
        f"F({df_c},{df_e}) = {F:.3f}, p = {p:.3g}, "
        f"partial eta2 = {ss_cond / (ss_cond + ss_err):.3f}"
        if ss_cond + ss_err > 0 else f"F({df_c},{df_e}) = {F:.3f}, p = {p:.3g}",
        np_line,
        "",
        "partial eta2: ~0.01 small, ~0.06 medium, ~0.14 large.",
        "Dropped subjects with missing conditions. If sphericity is doubtful,",
        "prefer the Friedman result or a corrected (Greenhouse-Geisser) test."])


def power_ttest(n_per_group, d, alpha=0.05):
    """Power of a two-sided, two-sample t-test for effect size d (Cohen)."""
    from scipy.stats import t as tdist, nct
    n = int(n_per_group)
    if n < 2:
        return 0.0
    dfree = 2 * n - 2
    nc = d * np.sqrt(n / 2.0)
    tc = tdist.ppf(1 - alpha / 2.0, dfree)
    return float(1 - nct.cdf(tc, dfree, nc) + nct.cdf(-tc, dfree, nc))


def sample_size_ttest(d, alpha=0.05, power=0.80):
    """Smallest n PER GROUP reaching the target power (two-sample, two-sided)."""
    if not d or not np.isfinite(d) or d == 0:
        raise ValueError("Give a non-zero effect size (Cohen's d).")
    for n in range(2, 100001):
        if power_ttest(n, abs(d), alpha) >= power:
            return n
    return None


def power_report(d, alpha=0.05, power=0.80, n=None):
    """Sample size for the target power, plus the achieved power at a given n."""
    lines = [f"Two-sample t-test, two-sided, alpha={alpha}, effect size d={d:g}"]
    need = sample_size_ttest(d, alpha, power)
    if need:
        lines.append(f"For {power*100:.0f}% power you need n = {need} PER GROUP "
                     f"({2*need} total).")
    if n:
        lines.append(f"With n = {int(n)} per group the power is "
                     f"{power_ttest(int(n), d, alpha)*100:.1f}%.")
    lines += ["", "Cohen's d rule of thumb: 0.2 small, 0.5 medium, 0.8 large.",
              "n is the INDEPENDENT unit (replicates/animals), not the number of cells."]
    return "\n".join(lines)


def find_outliers(df, value_col, group_col=None, method="grubbs", alpha=0.05):
    """Flag outliers by Grubbs (one at a time, iterated), IQR (1.5x) or MAD (3.5).
    Returns (flag_series aligned to df.index, display text)."""
    from scipy.stats import t as tdist
    v = pd.to_numeric(df[value_col], errors="coerce")
    flag = pd.Series(False, index=df.index)

    def flag_block(idx):
        x = v.loc[idx].dropna()
        if len(x) < 3:
            return []
        if method == "iqr":
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            return list(x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)].index)
        if method == "mad":
            med = x.median()
            mad = (x - med).abs().median() * 1.4826
            if mad == 0:
                return []
            return list(x[((x - med).abs() / mad) > 3.5].index)
        out, cur = [], x.copy()          # grubbs, iterated
        while len(cur) >= 3:
            sd = cur.std(ddof=1)
            if not sd or not np.isfinite(sd):
                break
            G = (cur - cur.mean()).abs() / sd
            i = G.idxmax()
            N = len(cur)
            tcrit = tdist.ppf(1 - alpha / (2 * N), N - 2)
            gcrit = ((N - 1) / np.sqrt(N)) * np.sqrt(tcrit ** 2 / (N - 2 + tcrit ** 2))
            if G[i] > gcrit:
                out.append(i); cur = cur.drop(i)
            else:
                break
        return out

    if group_col and group_col in df.columns:
        for _, idx in df.groupby(group_col).groups.items():
            flag.loc[flag_block(idx)] = True
    else:
        flag.loc[flag_block(df.index)] = True
    n = int(flag.sum())
    lines = [f"Outlier scan on {value_col} ({method}"
             + (f", within {group_col}" if group_col else "") + f") - {n} flagged",
             ""]
    if n:
        show = df.loc[flag, [c for c in [group_col, value_col] if c]].head(30)
        lines.append(show.to_string())
        if n > 30:
            lines.append(f"... and {n-30} more")
    lines += ["", "Flagged != invalid. Removing points changes your result: justify it,",
              "and report that you did. The new column records the flag."]
    return flag, "\n".join(lines)


def corr_with_p(df, cols, method="pearson"):
    """Correlation matrix with p-values (BH-corrected across the unique pairs).
    Returns (r DataFrame, p DataFrame, stars DataFrame)."""
    from scipy.stats import pearsonr, spearmanr
    cols = [c for c in cols if c in df.columns]
    if len(cols) < 2:
        raise ValueError("Select at least 2 numeric columns.")
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    k = len(cols)
    r = pd.DataFrame(np.eye(k), index=cols, columns=cols)
    p = pd.DataFrame(np.zeros((k, k)), index=cols, columns=cols)
    raw = []
    for i in range(k):
        for j in range(i + 1, k):
            s = X[[cols[i], cols[j]]].dropna()
            if len(s) < 3:
                rv, pv = np.nan, np.nan
            else:
                fn = pearsonr if method == "pearson" else spearmanr
                rv, pv = fn(s[cols[i]], s[cols[j]])
            r.iloc[i, j] = r.iloc[j, i] = rv
            raw.append(((i, j), pv))
    ps = [pv for _, pv in raw]
    adj = bh_correct([0 if not np.isfinite(x) else x for x in ps])
    for ((i, j), _), pa in zip(raw, adj):
        p.iloc[i, j] = p.iloc[j, i] = pa
    def star(x):
        return "***" if x < 0.001 else "**" if x < 0.01 else "*" if x < 0.05 else ""
    stars = p.map(lambda x: star(x) if np.isfinite(x) else "")
    for c in cols:
        stars.loc[c, c] = ""
    return r, p, stars


# ============================== bench math ==================================== #
def ddct(df, ct_col, gene_col, sample_col, group_col, housekeeping, reference_group):
    """qPCR relative quantification (2^-ddCt).
    Averages technical replicates per (sample, gene), computes dCt = Ct_target -
    Ct_housekeeping within each sample, ddCt against the mean dCt of the reference
    group, and fold change 2^-ddCt. Returns a tidy DataFrame."""
    d = df[[ct_col, gene_col, sample_col, group_col]].copy()
    d[ct_col] = pd.to_numeric(d[ct_col], errors="coerce")
    d = d.dropna()
    for c, nm in ((gene_col, "gene"), (sample_col, "sample"), (group_col, "group")):
        d[c] = d[c].astype(str)
    if housekeeping not in set(d[gene_col]):
        raise ValueError(f"Housekeeping gene '{housekeeping}' not found in {gene_col}.")
    if reference_group not in set(d[group_col]):
        raise ValueError(f"Reference group '{reference_group}' not found in {group_col}.")
    mean_ct = d.groupby([sample_col, group_col, gene_col], as_index=False)[ct_col].mean()
    hk = mean_ct[mean_ct[gene_col] == housekeeping][[sample_col, ct_col]]
    hk = hk.rename(columns={ct_col: "Ct_hk"})
    tgt = mean_ct[mean_ct[gene_col] != housekeeping]
    if tgt.empty:
        raise ValueError("No target gene besides the housekeeping gene.")
    m = tgt.merge(hk, on=sample_col, how="inner")
    if m.empty:
        raise ValueError("No sample has both the target and the housekeeping gene.")
    m["dCt"] = m[ct_col] - m["Ct_hk"]
    ref = (m[m[group_col] == reference_group]
           .groupby(gene_col)["dCt"].mean().rename("dCt_ref"))
    m = m.merge(ref, on=gene_col, how="left")
    m["ddCt"] = m["dCt"] - m["dCt_ref"]
    m["fold_change"] = 2.0 ** (-m["ddCt"])
    m["log2_fold"] = -m["ddCt"]
    return m.rename(columns={ct_col: "Ct_target"})[
        [sample_col, group_col, gene_col, "Ct_target", "Ct_hk",
         "dCt", "ddCt", "fold_change", "log2_fold"]]


def standard_curve(df, conc_col, signal_col, model="linear", unknown_signals=None):
    """Fit a standard curve on the rows that have a concentration, then read the
    unknowns back off the curve. model='linear' or '4pl'.
    Returns dict(text, r2, predict_conc, params)."""
    d = df[[conc_col, signal_col]].copy()
    d[conc_col] = pd.to_numeric(d[conc_col], errors="coerce")
    d[signal_col] = pd.to_numeric(d[signal_col], errors="coerce")
    std = d.dropna()
    if len(std) < 3:
        raise ValueError("Need at least 3 standards (rows with concentration AND signal).")
    x = std[conc_col].to_numpy(float); y = std[signal_col].to_numpy(float)
    if model == "4pl":
        fit = fit_4pl(x, y)
        a, b, c, dd, r2 = fit["a"], fit["b"], fit["c"], fit["d"], fit["r2"]

        def predict_conc(sig):
            sig = np.asarray(sig, float)
            with np.errstate(all="ignore"):
                ratio = (a - dd) / (sig - dd) - 1.0
                out = c * np.power(ratio, 1.0 / b)
            return np.where(np.isfinite(out), out, np.nan)
        params = dict(a=a, b=b, c=c, d=dd)
        eq = f"y = {dd:.4g} + ({a:.4g} - {dd:.4g}) / (1 + (x/{c:.4g})^{b:.4g})"
    else:
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        ss_res = float(np.sum((y - yhat) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")

        def predict_conc(sig):
            sig = np.asarray(sig, float)
            return (sig - intercept) / slope if slope else np.full(sig.shape, np.nan)
        params = dict(slope=slope, intercept=intercept)
        eq = f"y = {slope:.6g}x + {intercept:.6g}"
    lines = [f"Standard curve ({model}) - {len(std)} standards",
             eq, f"R2 = {r2:.5f}"]
    if r2 < 0.98:
        lines.append("Warning: R2 < 0.98 - check the standards before using this curve.")
    if unknown_signals is not None:
        vals = predict_conc(unknown_signals)
        lines.append(f"Interpolated {int(np.isfinite(vals).sum())} unknown(s).")
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
        out_of_range = int(np.sum((vals < lo) | (vals > hi)))
        if out_of_range:
            lines.append(f"Warning: {out_of_range} value(s) fall OUTSIDE the standard "
                         f"range [{lo:g}, {hi:g}] - extrapolation, treat with care.")
    return dict(text="\n".join(lines), r2=r2, predict_conc=predict_conc, params=params)


def michaelis_menten(s, v):
    """Fit v = Vmax*S/(Km+S). Returns dict(Km, Vmax, r2, predict)."""
    from scipy.optimize import curve_fit
    s = np.asarray(s, float); v = np.asarray(v, float)
    ok = np.isfinite(s) & np.isfinite(v)
    s, v = s[ok], v[ok]
    if len(s) < 3:
        raise ValueError("Need at least 3 points to fit Michaelis-Menten.")

    def f(x, vmax, km):
        return vmax * x / (km + x)
    p0 = [max(v.max(), 1e-9), max(np.median(s[s > 0]) if np.any(s > 0) else 1.0, 1e-9)]
    popt, _ = curve_fit(f, s, v, p0=p0, bounds=([0, 1e-12], [np.inf, np.inf]), maxfev=20000)
    vmax, km = float(popt[0]), float(popt[1])
    yhat = f(s, vmax, km)
    ss_res = float(np.sum((v - yhat) ** 2)); ss_tot = float(np.sum((v - v.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    return dict(Km=km, Vmax=vmax, r2=r2, predict=lambda xx: f(np.asarray(xx, float), vmax, km))


def growth_fit(t, y):
    """Exponential growth fit on log scale: y = y0*exp(mu*t).
    Returns dict(mu, doubling_time, r2, y0)."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y) & (y > 0)
    t, y = t[ok], y[ok]
    if len(t) < 3:
        raise ValueError("Need at least 3 positive points in the selected window.")
    ly = np.log(y)
    mu, b = np.polyfit(t, ly, 1)
    yhat = mu * t + b
    ss_res = float(np.sum((ly - yhat) ** 2)); ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    td = float(np.log(2) / mu) if mu > 0 else float("nan")
    return dict(mu=float(mu), doubling_time=td, r2=r2, y0=float(np.exp(b)))


def normalize_series(df, value_col, method, group_col=None, control=None, by_col=None):
    """Common bench normalisations. Returns a new Series.
    percent_control / fold_control / baseline_subtract use the mean of `control`
    (a level of group_col); divide_by divides row-wise by `by_col` (loading control);
    zscore and minmax are computed within group when group_col is given."""
    v = pd.to_numeric(df[value_col], errors="coerce")
    if method == "divide_by":
        den = pd.to_numeric(df[by_col], errors="coerce")
        return v / den.replace(0, np.nan)
    if method in ("percent_control", "fold_control", "baseline_subtract"):
        if not group_col or control is None:
            raise ValueError("Choose the group column and which level is the control.")
        g = df[group_col].astype(str)
        ref = v[g == str(control)].mean()
        if not np.isfinite(ref) or (ref == 0 and method != "baseline_subtract"):
            raise ValueError("The control mean is empty or zero.")
        if method == "percent_control":
            return v / ref * 100.0
        if method == "fold_control":
            return v / ref
        return v - ref
    if method in ("zscore", "minmax"):
        if group_col:
            g = df[group_col].astype(str)
            if method == "zscore":
                return v.groupby(g).transform(lambda s: (s - s.mean()) / s.std(ddof=1))
            return v.groupby(g).transform(lambda s: (s - s.min()) / (s.max() - s.min()))
        if method == "zscore":
            return (v - v.mean()) / v.std(ddof=1)
        return (v - v.min()) / (v.max() - v.min())
    raise ValueError(f"Unknown normalisation: {method}")


# ============================= quality of life ================================ #
def data_health(df):
    """Import sanity check: missing values, duplicates, constant columns, types."""
    rows = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        rows.append([str(c), str(s.dtype), f"{miss} ({miss/n*100:.1f}%)" if n else "0",
                     int(s.nunique(dropna=True)),
                     "yes" if s.nunique(dropna=True) <= 1 else ""])
    tbl = pd.DataFrame(rows, columns=["column", "dtype", "missing", "unique", "constant"])
    dups = int(df.duplicated().sum())
    warn = []
    if dups:
        warn.append(f"{dups} fully duplicated row(s).")
    allna = [c for c in df.columns if df[c].isna().all()]
    if allna:
        warn.append(f"Empty column(s): {', '.join(map(str, allna))}.")
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const:
        warn.append(f"Constant column(s): {', '.join(map(str, const))}.")
    for c in df.select_dtypes("object").columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        frac = conv.notna().mean()
        if 0.6 <= frac < 1.0:
            warn.append(f"'{c}' looks numeric but {(1-frac)*100:.0f}% of the values "
                        f"do not parse (decimal comma? stray text?).")
    text = f"{n} rows x {len(df.columns)} columns\n" + \
           ("\n".join("- " + w for w in warn) if warn else "- No obvious problems found.")
    return dict(text=text, columns=list(tbl.columns), rows=tbl.astype(str).values.tolist())


def plate_to_tidy(values_grid, map_grid=None, value_name="value", cond_name="condition"):
    """Turn a plate-reader grid (list of rows) into tidy rows: well, row, col, value
    (+ condition when a same-shaped map grid is given). Accepts 96 (8x12), 384 or any
    rectangular block; a leading header row/column of labels is ignored."""
    def clean(grid):
        g = [list(r) for r in grid if any(str(c).strip() != "" for c in r)]
        if not g:
            return []
        # drop a leading column-label row (1,2,3...) and a leading row-label column (A,B..)
        if all(str(c).strip().isdigit() or str(c).strip() == "" for c in g[0]):
            g = g[1:]
        if g and all(str(r[0]).strip().isalpha() or str(r[0]).strip() == "" for r in g):
            g = [r[1:] for r in g]
        return g
    V = clean(values_grid)
    M = clean(map_grid) if map_grid else None
    if not V:
        raise ValueError("Empty plate.")
    out = []
    for i, row in enumerate(V):
        for j, cell in enumerate(row):
            txt = str(cell).strip()
            if txt == "":
                continue
            val = pd.to_numeric(pd.Series([txt.replace(",", ".")]), errors="coerce").iloc[0]
            rec = {"well": f"{chr(65+i)}{j+1}", "row": chr(65 + i), "col": j + 1,
                   value_name: val}
            if M is not None and i < len(M) and j < len(M[i]):
                c = str(M[i][j]).strip()
                if c:
                    rec[cond_name] = c
            out.append(rec)
    if not out:
        raise ValueError("No non-empty wells found.")
    return pd.DataFrame(out)


def recommend_test(df, value_col, group_col, paired=False, subject_col=None):
    """Guided 'which test should I use?': inspects the design and the data
    (group count, n, normality, equal variance) and names the test, with the reason."""
    from scipy import stats as st
    d = df[[value_col, group_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    d[group_col] = d[group_col].astype(str)
    arrs = {g: s[value_col].to_numpy(float) for g, s in d.groupby(group_col)}
    arrs = {g: v for g, v in arrs.items() if len(v) > 0}
    k = len(arrs)
    if k < 2:
        return "Need at least two non-empty groups."
    ns = {g: len(v) for g, v in arrs.items()}
    small = min(ns.values()) < 8
    nonnormal, notes = [], []
    for g, v in arrs.items():
        if 3 <= len(v) <= 5000:
            try:
                if st.shapiro(v).pvalue < 0.05:
                    nonnormal.append(g)
            except Exception:
                pass
    try:
        eqvar = st.levene(*arrs.values()).pvalue >= 0.05
    except Exception:
        eqvar = True
    use_np = bool(nonnormal) or small
    if k == 2:
        test = ("Wilcoxon signed-rank" if use_np else "paired t-test") if paired else \
               ("Mann-Whitney U" if use_np else ("Student t-test" if eqvar else "Welch t-test"))
    else:
        test = ("Friedman" if use_np else "repeated-measures ANOVA") if paired else \
               ("Kruskal-Wallis" if use_np else "one-way ANOVA")
    notes.append(f"{k} groups, n = " + ", ".join(f"{g}:{n}" for g, n in ns.items()))
    notes.append("Design: " + ("paired / repeated measures" if paired else "independent groups"))
    notes.append("Normality (Shapiro): " +
                 (f"rejected for {', '.join(nonnormal)}" if nonnormal else "not rejected"))
    if small:
        notes.append("Smallest group < 8 - normality cannot really be judged; "
                     "the non-parametric route is safer.")
    notes.append("Equal variances (Levene): " + ("ok" if eqvar else "rejected -> Welch"))
    where = {"Mann-Whitney U": "Analysis > Compare groups (robust)",
             "Kruskal-Wallis": "Analysis > Compare groups (robust)",
             "Welch t-test": "Analysis > Compare groups (robust) (reports both)",
             "Student t-test": "Analysis > Compare groups (robust) (reports both)",
             "repeated-measures ANOVA": "Statistics > Repeated measures",
             "Friedman": "Statistics > Repeated measures (reported alongside)",
             }.get(test, "Analysis > Compare groups (robust)")
    if k > 2 and not paired:
        notes.append("3+ groups: run the omnibus test first, then corrected pairwise "
                     "comparisons (the app applies Benjamini-Hochberg).")
    return ("RECOMMENDED: " + test + "\nWhere: " + where + "\n\nWhy:\n"
            + "\n".join("- " + s for s in notes)
            + "\n\nTwo factors (e.g. treatment x time)? Use Statistics > Two-way ANOVA."
            + "\nRows not independent (many cells per replicate)? Aggregate first.")


# ======================= nested / hierarchical (anti pseudo-replication) ====== #
def nested_test(df, value_col, group_col, rep_col):
    """Nested (hierarchical) one-way test: cells nested in replicates nested in groups.

    The group F uses the BETWEEN-REPLICATE mean square as its error term, not the
    between-cell one. That is the whole point: the replicate is the experimental
    unit and the cells inside it are subsamples. Also reports the naive
    (cells-as-independent) p so the inflation is visible, and the ICC that causes it.
    With 2 groups this is the nested t test (t = sqrt(F)).
    """
    from scipy.stats import f as fdist, f_oneway
    if not (value_col and group_col and rep_col):
        raise ValueError("Choose the value, the group and the replicate column.")
    d = df[[value_col, group_col, rep_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    d[group_col] = d[group_col].astype(str)
    # a replicate label only means something inside its group (rep "1" of A != rep "1" of B)
    d["_rep"] = d[group_col] + " | " + d[rep_col].astype(str)
    if d[group_col].nunique() < 2:
        raise ValueError("Need at least 2 groups.")

    cells = d.groupby("_rep").size()
    reps = d.groupby("_rep")[value_col].mean()
    rep_group = d.groupby("_rep")[group_col].first()
    n_gr = cells.to_numpy(float)                       # cells per replicate
    m_gr = reps.to_numpy(float)                        # replicate means
    g_of = rep_group.to_numpy()
    groups = sorted(pd.unique(g_of))
    k, R, N = len(groups), len(m_gr), int(n_gr.sum())
    if R <= k:
        raise ValueError(
            "Only %d replicate(s) for %d groups. A nested test needs 2+ replicates in "
            "at least one group - otherwise the group effect and the replicate effect "
            "are the same thing." % (R, k))

    grand = float((n_gr * m_gr).sum() / N)
    ss_group = ss_rep = 0.0
    per_group = []
    for g in groups:
        sel = g_of == g
        ng, mg = n_gr[sel], m_gr[sel]
        Ng = ng.sum()
        Mg = float((ng * mg).sum() / Ng)
        ss_group += Ng * (Mg - grand) ** 2
        ss_rep += float((ng * (mg - Mg) ** 2).sum())
        per_group.append((g, int(sel.sum()), int(Ng), Mg))
    ss_cell = float(((d[value_col].to_numpy(float)
                      - d["_rep"].map(reps).to_numpy(float)) ** 2).sum())
    df_g, df_r, df_c = k - 1, R - k, N - R
    ms_g, ms_r = ss_group / df_g, ss_rep / df_r
    ms_c = ss_cell / df_c if df_c > 0 else float("nan")
    if ms_r <= 0:
        raise ValueError("Replicates inside a group have identical means - there is no "
                         "error term to test the group effect against.")
    F = ms_g / ms_r
    p = float(fdist.sf(F, df_g, df_r))
    eta2 = ss_group / (ss_group + ss_rep)              # partial eta^2 at replicate level

    # ICC: how much of the spread is really replicate-to-replicate. n0 is the usual
    # coefficient for the middle level of an unbalanced nested design.
    sq = {g: 0.0 for g in groups}
    tot = {g: 0.0 for g in groups}
    for g, n in zip(g_of, n_gr):
        sq[g] += n * n
        tot[g] += n
    n0 = (N - sum(sq[g] / tot[g] for g in groups)) / df_r if df_r > 0 else float("nan")
    var_rep = (ms_r - ms_c) / n0 if (n0 and n0 > 0 and np.isfinite(ms_c)) else float("nan")
    icc = var_rep / (var_rep + ms_c) if np.isfinite(var_rep) and (var_rep + ms_c) > 0 \
        else float("nan")
    if np.isfinite(icc):
        icc = max(0.0, icc)

    naive = [d.loc[d[group_col] == g, value_col].to_numpy(float) for g in groups]
    try:
        Fn, pn = f_oneway(*naive)
    except Exception:
        Fn = pn = float("nan")

    L = ["Nested %s on %s" % ("t test" if k == 2 else "one-way ANOVA", value_col),
         "Groups: %s   Replicates: %s" % (group_col, rep_col),
         "",
         "%-24s%6s%8s%12s" % ("group", "reps", "cells", "mean")]
    for g, r, ncell, mg in per_group:
        L.append("%-24s%6d%8d%12.4g" % (g[:23], r, ncell, mg))
    L += ["",
          "Group effect      F(%d,%d) = %.3f   p = %.3g" % (df_g, df_r, F, p),
          "   partial eta^2 = %.3f   (error term: between replicates, MS = %.4g)"
          % (eta2, ms_r)]
    if k == 2:
        L.append("   nested t = %.3f  (same p)" % np.sqrt(F))
    if np.isfinite(icc):
        L.append("   ICC = %.3f  (%.0f%% of the variance is between replicates, "
                 "not between cells)" % (icc, icc * 100))
    L += ["", "If every cell had been counted as independent: F = %.3f, p = %.3g"
          % (Fn, pn)]
    if np.isfinite(pn) and np.isfinite(p) and 0 < pn < p:
        L.append("   -> that naive p is %.0fx smaller, and it is wrong: cells from the"
                 % (p / pn))
        L.append("      same replicate are not independent. Report the nested p.")
    L += ["",
          "n for the test = %d replicates (not %d cells). Plot it with the SuperPlot:"
          % (R, N),
          "every cell faint, one big marker per replicate mean."]
    return "\n".join(L)


# ==================== pairs for the on-figure significance markers =========== #
def compare_pairs(df, value_col, group_col, alpha=0.05):
    """The same test and correction as robust_compare (Mann-Whitney, Benjamini-
    Hochberg for 3+ groups), returned as structured pairs. The figure brackets are
    drawn from THIS, so the markers and the written report cannot disagree."""
    from scipy import stats as st
    from itertools import combinations
    d = df[[value_col, group_col]].copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    d[group_col] = d[group_col].astype(str)
    arrs = {g: sub[value_col].to_numpy(float) for g, sub in d.groupby(group_col)}
    arrs = {g: a for g, a in arrs.items() if len(a) >= 2}
    if len(arrs) < 2:
        raise ValueError("Need at least 2 groups with n>=2.")
    names, raw = [], []
    for ga, gb in combinations(arrs.keys(), 2):
        _, pp = st.mannwhitneyu(arrs[ga], arrs[gb], alternative="two-sided")
        names.append((ga, gb))
        raw.append(float(pp))
    qs = bh_correct(raw) if len(raw) > 1 else raw      # a single pair needs no correction
    out = []
    for (ga, gb), pp, qq in zip(names, raw, qs):
        stars = "***" if qq < 1e-3 else "**" if qq < 1e-2 else "*" if qq < alpha else "ns"
        out.append(dict(g1=ga, g2=gb, p=pp, q=float(qq), stars=stars,
                        sig=bool(qq < alpha)))
    return out


# ================================= ROC / AUC ================================= #
def roc_analysis(df, score_col, label_col, positive=None, n_boot=400):
    """ROC curve for a continuous score against a binary outcome. Returns the curve,
    the AUC with a bootstrap CI95, and the Youden-optimal cutoff."""
    from sklearn.metrics import roc_curve, roc_auc_score
    d = df[[score_col, label_col]].copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d = d.dropna()
    lab = d[label_col].astype(str)
    levels = sorted(pd.unique(lab))
    if len(levels) != 2:
        raise ValueError("'%s' must have exactly 2 levels (found %d: %s)."
                         % (label_col, len(levels), ", ".join(map(str, levels[:5]))))
    pos = str(positive) if positive not in (None, "") else levels[1]
    if pos not in levels:
        raise ValueError("'%s' is not a level of %s." % (pos, label_col))
    y = (lab == pos).to_numpy(int)
    s = d[score_col].to_numpy(float)
    if y.sum() < 2 or (len(y) - y.sum()) < 2:
        raise ValueError("Need at least 2 cases in each class.")
    fpr, tpr, thr = roc_curve(y, s)
    auc = float(roc_auc_score(y, s))

    rng = np.random.default_rng(0)                     # fixed seed: reproducible CI
    boots = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) \
        if len(boots) > 20 else (float("nan"), float("nan"))

    j = int(np.argmax(tpr - fpr))                      # Youden J
    cut, sens, spec = float(thr[j]), float(tpr[j]), float(1 - fpr[j])
    text = "\n".join([
        "ROC: %s predicting %s = '%s'" % (score_col, label_col, pos),
        "n = %d  (%d positive, %d negative)" % (len(y), y.sum(), len(y) - y.sum()),
        "AUC = %.3f   CI95 [%.3f, %.3f]  (bootstrap, %d draws)" % (auc, lo, hi, len(boots)),
        "Youden cutoff = %.4g   sensitivity = %.3f   specificity = %.3f"
        % (cut, sens, spec),
        "",
        "AUC below 0.5 means the score runs the other way - swap the positive class."
        if auc < 0.5 else
        "The cutoff maximises sensitivity + specificity; that is not automatically the "
        "clinically right one."])
    return dict(fpr=fpr.tolist(), tpr=tpr.tolist(), auc=auc, ci=[lo, hi], cutoff=cut,
                sens=sens, spec=spec, positive=pos, n=int(len(y)), text=text)


# ===================== dose-response: do the curves differ? ================== #
def compare_curves_4pl(df, x_col, y_col, group_col):
    """Extra sum-of-squares F test: is ONE shared 4PL enough, or does each group need
    its own curve? This is the test behind 'is the IC50 different?'."""
    from scipy.stats import f as fdist
    d = df[[x_col, y_col, group_col]].copy()
    d[x_col] = pd.to_numeric(d[x_col], errors="coerce")
    d[y_col] = pd.to_numeric(d[y_col], errors="coerce")
    d = d.dropna()
    d[group_col] = d[group_col].astype(str)
    groups = [(g, sub) for g, sub in d.groupby(group_col) if len(sub) >= 4]
    if len(groups) < 2:
        raise ValueError("Need at least 2 groups with 4+ points each.")
    shared = fit_4pl(d[x_col], d[y_col])
    rss_sep, per = 0.0, []
    for g, sub in groups:
        fit = fit_4pl(sub[x_col], sub[y_col])
        rss_sep += fit["rss"]
        per.append((g, fit["ic50"], fit["b"], fit["r2"], len(sub)))
    N, k = int(shared["n"]), len(groups)
    df_shared, df_sep = N - 4, N - 4 * k
    if df_sep <= 0:
        raise ValueError("Too few points to fit a separate curve per group.")
    den = rss_sep / df_sep
    F = ((shared["rss"] - rss_sep) / (df_shared - df_sep)) / den if den > 0 else float("inf")
    p = float(fdist.sf(F, df_shared - df_sep, df_sep)) if np.isfinite(F) else 0.0
    L = ["Curve comparison (%s vs %s, by %s)" % (y_col, x_col, group_col), "",
         "%-20s%12s%9s%8s%6s" % ("group", "IC50", "Hill", "R2", "n")]
    for g, ic, b, r2, n in per:
        L.append("%-20s%12.4g%9.2f%8.3f%6d" % (g[:19], ic, b, r2, n))
    L += ["",
          "One shared curve  RSS = %.5g  (df %d)" % (shared["rss"], df_shared),
          "One curve/group   RSS = %.5g  (df %d)" % (rss_sep, df_sep),
          "F(%d,%d) = %.3f   p = %.3g" % (df_shared - df_sep, df_sep, F, p),
          ""]
    L.append("-> the groups need SEPARATE curves: the dose-response really differs."
             if p < 0.05 else
             "-> one shared curve fits as well: no evidence the curves differ.")
    L += ["",
          "This tests the whole curve at once (IC50, slope, plateaus). A difference here",
          "does not by itself say WHICH parameter moved - compare the IC50s above."]
    return "\n".join(L)


# ============================ Bland-Altman (agreement) ======================= #
def bland_altman(df, col_a, col_b):
    """Agreement between two methods measuring the same thing. Returns the plotting
    arrays plus the bias and the 95% limits of agreement."""
    from scipy.stats import t as tdist
    d = df[[col_a, col_b]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 3:
        raise ValueError("Need at least 3 paired measurements.")
    a, b = d[col_a].to_numpy(float), d[col_b].to_numpy(float)
    avg, diff = (a + b) / 2, a - b
    n = len(diff)
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(3.0 / n)                     # Bland & Altman's SE for the LoA
    tc = float(tdist.ppf(0.975, n - 1))
    text = "\n".join([
        "Bland-Altman: %s vs %s   (n = %d pairs)" % (col_a, col_b, n),
        "Bias (mean difference) = %.4g   CI95 [%.4g, %.4g]"
        % (bias, bias - tc * se_bias, bias + tc * se_bias),
        "Limits of agreement    = %.4g to %.4g   (bias +/- 1.96 SD)" % (lo, hi),
        "   lower LoA CI95 [%.4g, %.4g]" % (lo - tc * se_loa, lo + tc * se_loa),
        "   upper LoA CI95 [%.4g, %.4g]" % (hi - tc * se_loa, hi + tc * se_loa),
        "",
        "A bias CI95 that excludes 0 means a systematic offset between the methods.",
        "The LoA say how far apart a single pair of readings can be - whether that",
        "width is acceptable is a biological call, not a p value."])
    return dict(avg=avg.tolist(), diff=diff.tolist(), bias=bias, lo=lo, hi=hi,
                n=n, text=text)


# ------------------------------------------------------------------------------ #
# NMA (Filippi-Chiela 2012, PLoS ONE 7:e42522) and CellMorph (Quaiato de Oliveira
# 2025, FEBS J, doi:10.1111/febs.70339). Rules transcribed from the CellMorph
# spreadsheet (Data S1, sheet "Condition", cell AM13):
#   Large if area > mean_A + k_area*SD_A ; Small if area < mean_A - k_area*SD_A
#   Large: index < mean_I + t_LRLI*SD_I -> LR else LI
#   Small: index < mean_I + t_SRSI*SD_I -> SR else SI
#   else : index > mean_I + t_NI*SD_I   -> I  else N
# mean/SD come from the REFERENCE (healthy control) cells only; SD is the sample SD
# (Excel STDEV, ddof=1). The ellipse (semi-axes k_idx*SD_I, k_area*SD_A) never
# classifies: it is the QC picture (protocol: it should hold >= 90% of the
# reference cells; k usually 1.8-2.2).
# NMA has 7 classes: the small band is split SR | S | SI by two thresholds
# (inferência: NMA.xls is not in the supplied material; the split comes from the
# Text S2 caption "SR of S and S of SI" and the leftover S column of the CellMorph sheet).
# ------------------------------------------------------------------------------ #
MORPH_CLASSES = {"cellmorph": ("N", "I", "SR", "SI", "LR", "LI"),
                 "nma": ("N", "I", "SR", "S", "SI", "LR", "LI")}


def morph_settings(df, idx_col, area_col, ref_col=None, ref_vals=None, k_area=2.0,
                   k_idx=2.0, t_ni=2.0, t_lrli=2.0, t_srsi=2.0, t_ssi=3.0, method="cellmorph",
                   locked=None):
    """Reference statistics + thresholds. ref_vals: list of levels of ref_col that are
    the healthy reference; empty -> every row is the reference.
    locked: (mean idx, SD idx, mean area, SD area, n) frozen from an earlier view, so a
    filter does not move the lines; coverage is then measured on the reference cells
    still in df (NaN if none)."""
    d = df
    if ref_col and ref_col in df.columns and ref_vals:
        d = df[df[ref_col].astype(str).isin([str(v) for v in ref_vals])]
    x = pd.to_numeric(d[idx_col], errors="coerce")
    y = pd.to_numeric(d[area_col], errors="coerce")
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if locked:
        mx, sx, my, sy = map(float, locked[:4]); n_ref = int(locked[4])
    elif len(x) < 3:
        raise ValueError("Fewer than 3 reference cells — pick the healthy control level(s).")
    else:
        mx, sx, my, sy, n_ref = float(x.mean()), float(x.std()), float(y.mean()), float(y.std()), len(x)
    nma = method == "nma"
    t_ssi = max(float(t_ssi), float(t_srsi)) if nma else float(t_srsi)
    inside = ((x - mx) / (k_idx * sx)) ** 2 + ((y - my) / (k_area * sy)) ** 2 <= 1
    return dict(method="nma" if nma else "cellmorph", mx=mx, sx=sx, my=my, sy=sy,
                n_ref=int(n_ref), n_cov=int(len(x)), locked=bool(locked), k_area=float(k_area), k_idx=float(k_idx),
                large=my + k_area * sy, small=my - k_area * sy,
                t_ni=float(t_ni), t_lrli=float(t_lrli), t_srsi=float(t_srsi), t_ssi=t_ssi,
                x_ni=mx + t_ni * sx, x_lrli=mx + t_lrli * sx, x_srsi=mx + t_srsi * sx,
                x_ssi=mx + t_ssi * sx,
                coverage=float(inside.mean()) if len(x) else float("nan"))


def morph_classify(df, idx_col, area_col, st, names=None):
    """Class of each row (Series aligned to df.index; NaN where index/area is missing).
    names: optional {canonical: display} rename (e.g. {'N': 'Normal'})."""
    a = pd.to_numeric(df[area_col], errors="coerce").to_numpy(float)
    i = pd.to_numeric(df[idx_col], errors="coerce").to_numpy(float)
    large, small = a > st["large"], a < st["small"]
    conds = [large & (i < st["x_lrli"]), large,
             small & (i < st["x_srsi"])]
    labs = ["LR", "LI", "SR"]
    if st["method"] == "nma":
        conds.append(small & (i < st["x_ssi"])); labs.append("S")
    conds += [small, i > st["x_ni"]]; labs += ["SI", "I"]
    out = np.select(conds, labs, "N").astype(object)
    out[~(np.isfinite(a) & np.isfinite(i))] = None
    s = pd.Series(out, index=df.index, name="class")
    return s.map(lambda v: (names or {}).get(v, v) if v is not None else None)


def morph_summary(df, cls, group_col=None, rep_col=None, idx_col=None, area_col=None,
                  order=None):
    """Spreadsheet steps 13-16: per group, n and % of each class; with replicates, the
    mean +/- SD of the % across replicates (the replicate is the unit, not the cell);
    plus mean area / index per class. Returns (columns, rows)."""
    d = df.assign(__c=cls).dropna(subset=["__c"])
    g = d[group_col].astype(str) if group_col else pd.Series("all", index=d.index)
    classes = list(order) if order else sorted(d["__c"].unique())
    het = bool(idx_col and area_col)       # CV of area / index per group (Fig. S5C, S10M-P)
    cols = ["group", "n"] + [f"% {c}" for c in classes] + (["CV area", "CV index"] if het else [])
    rows = []
    for lv in pd.unique(g):
        sub = d[g == lv]
        cv = []
        if het:
            for col in (area_col, idx_col):
                v = pd.to_numeric(sub[col], errors="coerce")
                cv.append(f"{v.std() / v.mean():.3f}" if len(v.dropna()) > 1 and v.mean() else "—")
        if rep_col:
            pct = (sub.groupby(sub[rep_col].astype(str))["__c"].value_counts(normalize=True)
                   .unstack(fill_value=0).reindex(columns=classes, fill_value=0) * 100)
            cells = [f"{pct[c].mean():.1f} ± {pct[c].std():.1f}" if len(pct) > 1
                     else f"{pct[c].mean():.1f}" for c in classes]
            rows.append([f"{lv} ({len(pct)} rep)", len(sub)] + cells + cv)
        else:
            vc = sub["__c"].value_counts(normalize=True) * 100
            rows.append([lv, len(sub)] + [f"{vc.get(c, 0):.1f}" for c in classes] + cv)
    if het:                           # mean area / index of each class (NMA: the squares)
        for col, lab in ((area_col, "mean area"), (idx_col, "mean index")):
            v = pd.to_numeric(d[col], errors="coerce")
            m = v.groupby(d["__c"]).mean()
            rows.append([f"{lab} (all groups)", ""] +
                        [f"{m[c]:.4g}" if c in m.index else "" for c in classes] + ["", ""])
    return cols, rows


def morph_tracks(df, id_col, idx_col, area_col, cls, time_col=None):
    """trackingCellMorph: per cell, number of time points, CV (SD/mean) of area and of
    the index over time, and % of the time spent in each class. Returns (cols, rows)."""
    d = df.assign(__c=cls)
    if time_col:
        d = d.sort_values(time_col)
    classes = sorted(d["__c"].dropna().unique())
    cols = (["cell", "points", "CV area", "CV index", "VAR area", "VAR index"]
            + [f"% time {c}" for c in classes])
    rows = []
    cv = lambda v: f"{v.std() / v.mean():.3f}" if len(v.dropna()) > 1 and v.mean() else "—"
    var = lambda v: f"{v.var():.4g}" if len(v.dropna()) > 1 else "—"     # VAR.S, as the sheet
    for k, s in d.groupby(id_col, sort=True):
        a = pd.to_numeric(s[area_col], errors="coerce")
        x = pd.to_numeric(s[idx_col], errors="coerce")
        vc = s["__c"].value_counts(normalize=True) * 100
        rows.append([str(k), int(len(s)), cv(a), cv(x), var(a), var(x)]
                    + [f"{vc.get(c, 0):.0f}" for c in classes])
    return cols, rows


def morph_deltas(df, id_col, cols, time_col=None):
    """trackingCellMorph 'Delta' = value(t) / value(t-1) within each cell - a RATIO, as in
    the spreadsheet (Data S2, Cell1!K45 = C14/C13), not a difference. NaN at each cell's
    first time point. Returns {new_column_name: Series aligned to df.index}."""
    d = df.sort_values(time_col) if time_col else df
    out = {}
    for c in cols:
        v = pd.to_numeric(d[c], errors="coerce")
        out[f"delta_{c}"] = (v / v.groupby(d[id_col]).shift(1)).reindex(df.index)
    return out


def _demo():
    """Self-check for the maths above (run: python -m core.stats)."""
    rng = np.random.default_rng(7)
    # 3 replicates per group, 40 cells each; the replicate offset is the real signal
    rows = []
    for g, shift in (("ctrl", 0.0), ("drug", 1.2)):
        for r in range(3):
            off = rng.normal(shift, 0.5)
            for _ in range(40):
                rows.append((g, "r%d" % r, off + rng.normal(0, 1)))
    d = pd.DataFrame(rows, columns=["grp", "rep", "val"])
    out = nested_test(d, "val", "grp", "rep")
    assert "Nested t test" in out, out
    # the nested p must be larger (honest) than the cells-as-independent one
    nested_p = float(out.split("p = ")[1].split()[0])
    naive_p = float(out.split("independent: F = ")[1].split("p = ")[1].split()[0])
    assert nested_p > naive_p, (nested_p, naive_p)

    # nested F on a balanced design == one-way ANOVA on the replicate means
    from scipy.stats import f_oneway
    means = d.groupby(["grp", "rep"])["val"].mean().reset_index()
    _, p_means = f_oneway(*[s["val"].to_numpy() for _, s in means.groupby("grp")])
    assert abs(nested_p - p_means) / p_means < 5e-3, (nested_p, p_means)   # %.3g printing

    pairs = compare_pairs(d, "val", "grp")
    assert len(pairs) == 1 and pairs[0]["stars"] in ("*", "**", "***", "ns")

    # ROC: a score that separates perfectly must give AUC 1
    perfect = pd.DataFrame({"s": [1, 2, 3, 9, 10, 11], "y": list("aaabbb")})
    assert abs(roc_analysis(perfect, "s", "y", "b", n_boot=50)["auc"] - 1.0) < 1e-9

    # Bland-Altman: identical methods -> zero bias
    same = pd.DataFrame({"m1": [1.0, 2, 3, 4], "m2": [1.0, 2, 3, 4]})
    assert abs(bland_altman(same, "m1", "m2")["bias"]) < 1e-12

    # curve comparison: identical groups -> no evidence of a difference
    x = np.tile([0.01, 0.1, 1, 10, 100, 1000], 2)
    y = 100 / (1 + (x / 5.0) ** 1.3)
    dd = pd.DataFrame({"x": x, "y": y, "g": ["a"] * 6 + ["b"] * 6})
    assert "one shared curve fits as well" in compare_curves_4pl(dd, "x", "y", "g")
    print("stats self-check OK")


if __name__ == "__main__":
    _demo()
