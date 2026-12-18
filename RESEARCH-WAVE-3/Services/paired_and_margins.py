from pathlib import Path
import json, hashlib, platform
import numpy as np, pandas as pd, scipy
from scipy.linalg import lstsq as qr_lstsq
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "RESEARCH-WAVE-2/Services/stata-original"
PN = pd.read_stata(
    DATA / "dataverse_dataset_PN_2015-12-12.dta", convert_categoricals=False
)
MN = pd.read_stata(
    DATA / "dataverse_dataset_MN_2015-12-10.dta", convert_categoricals=False
)
G = ["distance_grid_km", "distance_road_km", "slope_mean", "elevation_mean"]
S = ["h96", "density96", "noschool96", "lowincome96", "median1996"]
B = ["noel1996"] + G + S
C = ["D_noschool", "Dmedian", "Dh", "D_density"]


def mm(a, b):
    return (
        np.einsum("ij,jk->ik", a, b, optimize=False)
        if b.ndim == 2
        else np.einsum("ij,j->i", a, b, optimize=False)
    )


def js(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def matrix_audit(v):
    ev = np.linalg.eigvalsh((v + v.T) / 2)
    tol = 1e-10 * max(1, float(abs(ev).max()))
    return {
        "min_eigenvalue": float(ev.min()),
        "max_eigenvalue": float(ev.max()),
        "eigenvalues": [float(a) for a in ev],
        "negative_beyond_tolerance": int(sum(ev < -tol)),
        "tolerance": tol,
        "negative_diagonal_entries": int(sum(np.diag(v) < 0)),
    }


def fit_base(x, y):
    xs = x.to_numpy(float)
    ys = np.array(y, dtype=float)
    sc = np.sqrt(np.sum(xs * xs, axis=0))
    sc[sc == 0] = 1
    z = xs / sc
    b, _, rank, _ = np.linalg.lstsq(z, ys, rcond=None)
    if rank != xs.shape[1]:
        raise ValueError(f"Unresolved collinearity: rank {rank}/{xs.shape[1]}")
    u = ys - mm(z, b)
    bread = np.linalg.inv(mm(z.T, z))
    return b / sc, u, bread, z, sc, int(rank)


def score_meat(scores, ids):
    _, g = np.unique(ids, return_inverse=True, axis=0)
    tot = np.zeros((int(g.max()) + 1, scores.shape[1]))
    np.add.at(tot, g, scores)
    return mm(tot.T, tot), len(tot)


def coeffs(beta, v, names, crit, df=None):
    out = {}
    for i, name in enumerate(names):
        var = float(v[i, i])
        se = np.sqrt(var) if var >= 0 else None
        z = float(beta[i] / se) if se and se > 0 else None
        out[name] = {
            "b": float(beta[i]),
            "se": float(se) if se is not None else None,
            "p": float(2 * (t.sf(abs(z), df) if df else norm.sf(abs(z))))
            if z is not None
            else None,
            "lo95": float(beta[i] - crit * se) if se is not None else None,
            "hi95": float(beta[i] + crit * se) if se is not None else None,
        }
    return out


# Check pair membership and repeated observations.
g = PN.groupby("PN_pairs", sort=True)
audit = {
    "rows": len(PN),
    "pairs": g.ngroups,
    "unique_tracts": int(PN.PN_CODE_1996.nunique()),
    "unique_municipalities": int(PN.MN_code.nunique()),
    "unique_borders": int(PN.MN_border.nunique()),
    "municipality_border_intersections": len(
        PN[["MN_code", "MN_border"]].drop_duplicates()
    ),
    "pair_size_counts": {str(k): int(v) for k, v in g.size().value_counts().items()},
    "municipalities_per_pair": {
        str(k): int(v) for k, v in g.MN_code.nunique().value_counts().items()
    },
    "borders_per_pair": {
        str(k): int(v) for k, v in g.MN_border.nunique().value_counts().items()
    },
    "provinces_per_pair": {
        str(k): int(v) for k, v in g.Province.nunique().value_counts().items()
    },
    "max_tract_repetition": int(PN.PN_CODE_1996.value_counts().max()),
    "missing_cells": int(PN.isna().sum().sum()),
}
assert (
    (g.size() == 2).all()
    and (g.MN_code.nunique() == 2).all()
    and (g.MN_border.nunique() == 1).all()
)
pair_support = {}
for v in ["VA_nonwhite_MN"] + G + S + ["noel1996"]:
    diff = g[v].max() - g[v].min()
    pair_support[v] = {
        "mean_abs_pair_difference": float(diff.mean()),
        "median_abs_pair_difference": float(diff.median()),
        "p95_abs_pair_difference": float(diff.quantile(0.95)),
        "max_abs_pair_difference": float(diff.max()),
    }
audit["pair_covariate_differences"] = pair_support
js(ROOT / "paired-data-audit.json", audit)

T3 = []
validation = []
specs = [
    (["VA_nonwhite_MN"], False),
    (["VA_nonwhite_MN"], True),
    (["VA_nonwhite_MN"] + G, True),
    (["VA_nonwhite_MN"] + G + S, True),
    (["VA_nonwhite_MN"] + B, True),
    (["VA_nonwhite_MN"] + B + C, True),
    (["VA_black96_MN", "VA_Coloured96_MN", "VA_Indian96_MN"] + B + C, True),
]
for j, (terms, prov) in enumerate(specs, 1):
    x = PN[terms].astype(float).copy()
    if prov:
        x = pd.concat(
            [
                x,
                pd.get_dummies(
                    PN.Province, prefix="province", drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
    xw = x - x.groupby(PN.PN_pairs).transform("mean")
    y_double = PN.D_El_light.astype(float)
    yw = y_double - y_double.groupby(PN.PN_pairs).transform("mean")
    keep = np.sqrt(np.sum(xw.to_numpy() ** 2, axis=0)) > 1e-10
    omitted = list(xw.columns[~keep])
    x = x.loc[:, keep]
    xw = xw.loc[:, keep]
    beta, u, bread, z, sc, rank = fit_base(xw, yw)
    scores = z * u[:, None]
    ma, ga = score_meat(scores, PN.MN_code.to_numpy())
    mb, gb = score_meat(scores, PN.MN_border.to_numpy())
    mab, gab = score_meat(scores, PN[["MN_code", "MN_border"]].to_numpy())
    meat = ma + mb - mab
    vs = mm(mm(bread, meat), bread)
    vs = (vs + vs.T) / 2
    v = vs / sc[:, None] / sc[None, :]
    # xtivreg2 fe cluster(), no small option: no FE or finite-cluster multiplier; normal inference.
    result = {
        "model": f"T3_{j}",
        "n": len(PN),
        "pairs": g.ngroups,
        "rank": rank,
        "residual_df_no_cluster": len(PN) - g.ngroups - rank,
        "reported_cluster_df": min(ga, gb) - 1,
        "municipal_clusters": ga,
        "border_clusters": gb,
        "intersection_clusters": gab,
        "finite_multiplier": 1,
        "inference": "normal (original no-small convention)",
        "omitted_zero_within_columns": omitted,
        "within_r2": float(1 - np.sum(u * u) / np.sum(yw * yw)),
        "overall_r2_correlation": float(
            np.corrcoef(PN.D_El_light, mm(x.to_numpy(float), beta))[0, 1] ** 2
        ),
        "covariance_audit_scaled": matrix_audit(vs),
        "coefficients": coeffs(beta, v, list(xw.columns), norm.ppf(0.975)),
        "names": list(xw.columns),
        "covariance": v.tolist(),
    }
    T3.append(result)
    # Independent two-observation first-difference coefficient solution via pivoted QR.
    allcols = (
        pd.concat(
            [
                pd.DataFrame(
                    {"PN_pairs": PN.PN_pairs, "D_El_light": PN.D_El_light.astype(float)}
                ),
                x,
            ],
            axis=1,
        )
        .sort_values(["PN_pairs"])
        .groupby("PN_pairs", sort=True)
    )
    # max/min row not variable values: arbitrary consistent row order within each pair.
    first = allcols.first()
    last = allcols.last()
    dx = (last[x.columns] - first[x.columns]).to_numpy(float)
    dy = (last.D_El_light - first.D_El_light).to_numpy(float)
    dc = np.sqrt(np.sum(dx * dx, axis=0))
    bb, _, rk, _ = qr_lstsq(dx / dc, dy, lapack_driver="gelsy")
    bb = bb / dc
    validation.append(
        {
            "model": f"T3_{j}",
            "independent_difference_QR_max_abs_coef_difference": float(
                np.max(abs(beta - bb))
            ),
            "rank": int(rk),
        }
    )
    if j == 5:
        # Explicit Python dictionary aggregation provides an independent meat computation.
        def loop_meat(cols):
            groups = {}
            keys = PN[cols].itertuples(index=False, name=None)
            for key, score in zip(keys, scores):
                groups[key] = groups.get(key, np.zeros(len(score))) + score
            ans = np.zeros((scores.shape[1], scores.shape[1]))
            for score in groups.values():
                ans += np.outer(score, score)
            return ans

        lm = (
            loop_meat(["MN_code"])
            + loop_meat(["MN_border"])
            - loop_meat(["MN_code", "MN_border"])
        )
        validation[-1]["explicit_loop_meat_relative_max_difference"] = float(
            np.max(abs(lm - meat)) / max(1, float(np.max(abs(meat))))
        )
        validation[-1]["explicit_loop_covariance_max_difference"] = float(
            np.max(abs(mm(mm(bread, lm), bread) - vs))
        )
js(ROOT / "table3-models.json", T3)
js(ROOT / "table3-numerical-validation.json", validation)
comparison = []
for j, term, b, se, r2w in [
    (1, "VA_nonwhite_MN", 0.264, 0.052, 0.015),
    (2, "VA_nonwhite_MN", 0.254, 0.057, 0.017),
    (3, "VA_nonwhite_MN", 0.248, 0.056, 0.024),
    (4, "VA_nonwhite_MN", 0.181, 0.056, 0.066),
    (5, "VA_nonwhite_MN", 0.160, 0.055, 0.080),
    (6, "VA_nonwhite_MN", 0.184, 0.056, 0.087),
    (7, "VA_black96_MN", 0.250, 0.064, 0.093),
    (7, "VA_Coloured96_MN", -0.023, 0.081, 0.093),
    (7, "VA_Indian96_MN", 0.187, 0.075, 0.093),
]:
    m = T3[j - 1]
    c = m["coefficients"][term]
    comparison.append(
        {
            "model": j,
            "term": term,
            "published_b": b,
            "computed_b": c["b"],
            "published_se": se,
            "computed_se": c["se"],
            "published_within_r2": r2w,
            "computed_within_r2": m["within_r2"],
            "b_rounding_agrees": abs(b - c["b"]) < 0.0005,
            "se_rounding_agrees": abs(se - c["se"]) < 0.0005,
            "within_r2_rounding_agrees": abs(r2w - m["within_r2"]) < 0.0005,
        }
    )
js(ROOT / "table3-published-comparison.json", comparison)

# Fully interacted municipal model, original Table4 formal comparison.
MN["Eskom"] = 1 - MN.munidist
x = pd.DataFrame({"Intercept": np.ones(len(MN))})
x["franchise"] = MN.VA_nonwhite
for q in [1, 2, 3]:
    x[f"q{q}"] = (MN.seatshare_q == q).astype(float)
    x[f"franchise:q{q}"] = MN.VA_nonwhite * x[f"q{q}"]
for vname in B:
    x[vname] = MN[vname]
x = pd.concat(
    [x, pd.get_dummies(MN.Province, prefix="province", drop_first=True, dtype=float)],
    axis=1,
)
xbase = x.copy()
for vname in xbase.columns:
    x[vname + ":Eskom"] = xbase[vname] * MN.Eskom
beta, u, bread, z, sc, rank = fit_base(x, MN.D_El_light)
vs = mm(mm(bread, mm(z.T, (u * u)[:, None] * z)), bread) * len(MN) / (len(MN) - rank)
v = vs / sc[:, None] / sc[None, :]
df = len(MN) - rank
names = list(x.columns)
crit = t.ppf(0.975, df)
model = {
    "n": len(MN),
    "rank": rank,
    "df": df,
    "names": names,
    "coef": beta.tolist(),
    "covariance": v.tolist(),
    "covariance_audit_scaled": matrix_audit(vs),
    "covariance_type": "HC1",
    "inference": "t residual df",
}
js(ROOT / "fully-interacted-municipal-model.json", model)


def contrast(weights, label):
    c = np.zeros(len(names))
    for k, w in weights.items():
        c[names.index(k)] = w
    b = float(np.sum(c * beta))
    variance = float(np.einsum("i,ij,j->", c, v, c, optimize=False))
    if variance < 0:
        raise ValueError("negative contrast variance")
    se = float(np.sqrt(variance))
    return {
        "label": label,
        "b": b,
        "se": se,
        "lo95": b - crit * se,
        "hi95": b + crit * se,
        "p": float(2 * t.sf(abs(b / se), df)),
        "df": df,
        "weights": weights,
        "b_per10pp": 10 * b,
        "lo95_per10pp": 10 * (b - crit * se),
        "hi95_per10pp": 10 * (b + crit * se),
    }


slopes = []
contrasts = []
support = []
for q in [0, 1, 2, 3]:
    for esk in [0, 1]:
        weights = {"franchise": 1}
        if q:
            weights[f"franchise:q{q}"] = 1
        if esk:
            weights["franchise:Eskom"] = 1
            if q:
                weights[f"franchise:q{q}:Eskom"] = 1
        c = contrast(weights, f"{'Eskom' if esk else 'Municipal'} Q{q + 1}")
        c.update(distributor="Eskom" if esk else "Municipal", quarter=q + 1)
        slopes.append(c)
        cell = MN[(MN.seatshare_q == q) & (MN.Eskom == esk)]
        support.append(
            {
                "distributor": c["distributor"],
                "quarter": q + 1,
                "n": len(cell),
                "franchise_min": float(cell.VA_nonwhite.min()),
                "franchise_max": float(cell.VA_nonwhite.max()),
                "franchise_p05": float(cell.VA_nonwhite.quantile(0.05)),
                "franchise_p25": float(cell.VA_nonwhite.quantile(0.25)),
                "franchise_median": float(cell.VA_nonwhite.median()),
                "franchise_p75": float(cell.VA_nonwhite.quantile(0.75)),
                "franchise_p95": float(cell.VA_nonwhite.quantile(0.95)),
                "franchise_at_least_99_count": int(sum(cell.VA_nonwhite >= 99)),
                "electrification_change_mean": float(cell.D_El_light.mean()),
            }
        )
    weights = {"franchise:Eskom": 1}
    if q:
        weights[f"franchise:q{q}:Eskom"] = 1
    c = contrast(weights, f"Eskom minus municipal Q{q + 1}")
    c["quarter"] = q + 1
    contrasts.append(c)
js(ROOT / "full-franchise-slopes.json", slopes)
js(ROOT / "distributor-full-slope-contrasts.json", contrasts)
js(ROOT / "marginal-slope-cell-support.json", support)
js(
    ROOT / "q4-increment-difference.json",
    contrast(
        {"franchise:q3:Eskom": 1},
        "Eskom minus municipal difference in Q4-vs-Q1 slope increments",
    ),
)
# Independent split-sample marginal slopes and variances should agree aside from pooled HC1 finite correction.
splitcheck = []
for esk in [0, 1]:
    mask = (MN.Eskom == esk).to_numpy()
    xx = xbase.loc[mask]
    bb, uu, br, zz, ss, rk = fit_base(xx, MN.loc[mask, "D_El_light"])
    cv = (
        mm(mm(br, mm(zz.T, (uu * uu)[:, None] * zz)), br)
        * sum(mask)
        / (sum(mask) - rk)
        / ss[:, None]
        / ss[None, :]
    )
    for q in [0, 1, 2, 3]:
        w = np.zeros(len(xx.columns))
        w[list(xx.columns).index("franchise")] = 1
        if q:
            w[list(xx.columns).index(f"franchise:q{q}")] = 1
        b = float(np.sum(w * bb))
        se = float(np.sqrt(np.einsum("i,ij,j->", w, cv, w, optimize=False)))
        pooled = next(
            s
            for s in slopes
            if s["quarter"] == q + 1
            and s["distributor"] == ("Eskom" if esk else "Municipal")
        )
        splitcheck.append(
            {
                "Eskom": esk,
                "quarter": q + 1,
                "split_b": b,
                "fully_interacted_b": pooled["b"],
                "coefficient_difference": b - pooled["b"],
                "split_hc1_se": se,
                "fully_interacted_hc1_se": pooled["se"],
                "pooled_HC1_multiplier": len(MN) / (len(MN) - rank),
                "split_HC1_multiplier": sum(mask) / (sum(mask) - rk),
            }
        )
js(ROOT / "split-vs-full-validation.json", splitcheck)
# Export coefficient tables.
rows = []
for m in T3:
    for name, c in m["coefficients"].items():
        rows.append({"model": m["model"], "term": name, "n": m["n"], **c})
pd.DataFrame(rows).to_csv(ROOT / "table3-coefficients.csv", index=False)
pd.DataFrame(slopes).drop(columns="weights").to_csv(
    ROOT / "full-franchise-slopes.csv", index=False
)
pd.DataFrame(contrasts).drop(columns="weights").to_csv(
    ROOT / "distributor-full-slope-contrasts.csv", index=False
)
# Record package versions and source hashes.
js(
    ROOT / "manifest.json",
    {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "data_files": [
            {
                "file": str(f.relative_to(ROOT.parents[1])),
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            }
            for f in DATA.glob("*.dta")
        ],
        "method_sources": [
            {
                "file": str(f.relative_to(ROOT)),
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            }
            for f in (ROOT / "sources").glob("*")
            if f.is_file()
        ],
    },
)
print(
    "Table3 published slope/SE agreement:",
    all(c["b_rounding_agrees"] and c["se_rounding_agrees"] for c in comparison),
)
print(
    "Table3 within-R2 agreements:",
    sum(c["within_r2_rounding_agrees"] for c in comparison),
    "of",
    len(comparison),
)
for m in T3:
    print(
        m["model"],
        m["coefficients"][list(m["coefficients"])[0]],
        "PSD negative",
        m["covariance_audit_scaled"]["negative_beyond_tolerance"],
    )
for s in slopes:
    print(s["label"], s["b_per10pp"], s["lo95_per10pp"], s["hi95_per10pp"])
