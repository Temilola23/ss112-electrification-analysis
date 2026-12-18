from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
D = pd.read_stata(
    ROOT / "stata-original/dataverse_dataset_MN_2015-12-10.dta",
    convert_categoricals=False,
)
P = pd.read_stata(
    ROOT / "stata-original/dataverse_dataset_PN_2015-12-12.dta",
    convert_categoricals=False,
)
G = ["distance_grid_km", "distance_road_km", "slope_mean", "elevation_mean"]
S = ["h96", "density96", "noschool96", "lowincome96", "median1996"]
B = ["noel1996"] + G + S
C = ["D_noschool", "Dmedian", "Dh", "D_density"]
RESULTS = []


def mm(a, b):
    return (
        np.einsum("ij,jk->ik", a, b, optimize=False)
        if b.ndim == 2
        else np.einsum("ij,j->i", a, b, optimize=False)
    )


def design(d, terms, province=True):
    x = pd.DataFrame({"Intercept": np.ones(len(d))}, index=d.index)
    for term in terms:
        if ":" in term:
            a, b = term.split(":")
            x[term] = d[a] * d[b]
        else:
            x[term] = d[term]
    if province:
        x = pd.concat(
            [
                x,
                pd.get_dummies(
                    d["Province"], prefix="Province", drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
    return x


def ols(
    label, y="D_El_light", terms=None, d=None, province=True, hc="HC1", custom=None
):
    if d is None:
        d = D
    x = design(d, terms or [], province) if custom is None else custom
    sample = pd.concat([d[y], x], axis=1).dropna()
    yv = sample[y].to_numpy(float)
    xm = sample[x.columns].to_numpy(float)
    scale = np.sqrt(np.sum(xm * xm, axis=0))
    scale[scale == 0] = 1
    xs = xm / scale
    beta, _, rank, _ = np.linalg.lstsq(xs, yv, rcond=None)
    if rank != xs.shape[1]:
        raise ValueError(f"{label} rank deficient {rank}/{xs.shape[1]}")
    resid = yv - mm(xs, beta)
    n = len(yv)
    k = int(rank)
    bread = np.linalg.inv(mm(xs.T, xs))
    w = resid**2
    if hc == "HC3":
        w = w / (1 - np.einsum("ij,jk,ik->i", xs, bread, xs)) ** 2
    meat = mm(xs.T, w[:, None] * xs)
    cov = mm(mm(bread, meat), bread)
    if hc == "HC1":
        cov *= n / (n - k)
    coef = beta / scale
    cov = cov / scale[:, None] / scale[None, :]
    se = np.sqrt(np.diag(cov))
    crit = t.ppf(0.975, n - k)
    out = {
        "model": label,
        "outcome": y,
        "n": n,
        "k": k,
        "df": n - k,
        "covariance": hc,
        "r2": float(1 - np.sum(resid * resid) / np.sum((yv - yv.mean()) ** 2)),
        "coefficients": {
            v: {
                "b": float(coef[i]),
                "se": float(se[i]),
                "t": float(coef[i] / se[i]),
                "p": float(2 * t.sf(abs(coef[i] / se[i]), n - k)),
                "lo95": float(coef[i] - crit * se[i]),
                "hi95": float(coef[i] + crit * se[i]),
            }
            for i, v in enumerate(x.columns)
        },
    }
    RESULTS.append(out)
    return out, coef, cov, x.columns


# Published Table 1; all seven original specifications.
for i, (terms, pr) in enumerate(
    [
        (["VA_nonwhite"], False),
        (["VA_nonwhite"], True),
        (["VA_nonwhite"] + G, True),
        (["VA_nonwhite"] + G + S, True),
        (["VA_nonwhite"] + B, True),
        (["VA_nonwhite"] + B + C, True),
        (["VA_black96", "VA_Coloured96", "VA_Indian96"] + B + C, True),
    ],
    1,
):
    ols(f"T1_{i}", terms=terms, province=pr)
# Table 2 col.5 and col.6, two time contrasts.
for outcome in ["D_night", "D_night92"]:
    for changes in [False, True]:
        ols(
            f"T2_{outcome}_{'changes' if changes else 'baseline'}",
            y=outcome,
            terms=["VA_nonwhite"] + B + (C if changes else []),
        )
# Table 4, including fixed seat-share intervals defined in original data.
D["q1"] = (D.seatshare_q == 1).astype(int)
D["q2"] = (D.seatshare_q == 2).astype(int)
D["q3"] = (D.seatshare_q == 3).astype(int)
for i in range(1, 11):
    d = (
        D
        if i not in [3, 4, 6, 7, 9, 10]
        else D.loc[D.munidist == (0 if i in [3, 6, 9] else 1)]
    )
    terms = (["seatshare"] if i == 2 else ["VA_nonwhite", "seatshare"]) + B
    if i in [5, 6, 7]:
        terms = ["VA_nonwhite", "seatshare", "VA_nonwhite:seatshare"] + B
    if i in [8, 9, 10]:
        terms = [
            "VA_nonwhite",
            "q1",
            "q2",
            "q3",
            "VA_nonwhite:q1",
            "VA_nonwhite:q2",
            "VA_nonwhite:q3",
        ] + B
    ols(f"T4_{i}", terms=terms, d=d)
# Full interactions reproduce the split estimates and formally test their difference.
D["Eskom"] = 1 - D.munidist
x = design(
    D,
    [
        "VA_nonwhite",
        "q1",
        "q2",
        "q3",
        "VA_nonwhite:q1",
        "VA_nonwhite:q2",
        "VA_nonwhite:q3",
    ]
    + B,
)
x0 = x.copy()
for v in x0.columns:
    x[v + ":Eskom"] = x0[v] * D.Eskom
ols("T4_fully_interacted", custom=x)
# Fixed, published sensitivity checks.
ols("baseline_HC3", terms=["VA_nonwhite"] + B, hc="HC3")
for prov in sorted(D.Province.unique()):
    ols("omit_" + prov, terms=["VA_nonwhite"] + B, d=D.loc[D.Province != prov])
for cutoff in [90, 80, 70, 60, 50, 40]:
    ols(
        "ceiling_lt_" + str(cutoff),
        terms=["VA_nonwhite"] + B,
        d=D.loc[D.Electricity96 < cutoff],
    )

audit = {}
for label, d in [("municipality", D.iloc[:, :34]), ("paired_tract", P)]:
    audit[label] = {
        "shape": list(d.shape),
        "unique_municipalities": int(d.MN_code.nunique()),
        "duplicated_rows": int(d.duplicated().sum()),
        "missing_by_variable": {k: int(v) for k, v in d.isna().sum().items()},
        "columns": list(d.columns),
        "summary": json.loads(d.describe(include="all").to_json()),
    }
audit["municipality"]["id_unique"] = bool(D.MN_code.is_unique)
audit["municipality"]["distributor_counts"] = {
    str(k): int(v) for k, v in D.munidist.value_counts().items()
}
audit["municipality"]["province_counts"] = {
    str(k): int(v) for k, v in D.Province.value_counts().items()
}
audit["municipality"]["max_abs_difference_identity"] = {
    out: float(np.max(np.abs(D[out] - (D[a] - D[b]))))
    for out, a, b in [
        ("D_El_light", "Electricity01", "Electricity96"),
        ("D_night", "nightlight2001", "nightlight1996"),
        ("D_night92", "nightlight1996", "nightlight1992"),
    ]
}
audit["paired_tract"]["unique_pairs"] = int(P.PN_pairs.nunique())
audit["paired_tract"]["unique_municipal_borders"] = int(P.MN_border.nunique())
audit["paired_tract"]["unique_census_tracts"] = int(P.PN_CODE_1996.nunique())
(ROOT / "data-audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
(ROOT / "model-results.json").write_text(json.dumps(RESULTS, indent=2, allow_nan=False))
rows = []
for m in RESULTS:
    for term, v in m["coefficients"].items():
        rows.append(
            {
                "model": m["model"],
                "outcome": m["outcome"],
                "n": m["n"],
                "df": m["df"],
                "r2": m["r2"],
                "covariance": m["covariance"],
                "term": term,
                **v,
            }
        )
pd.DataFrame(rows).to_csv(ROOT / "model-coefficients.csv", index=False)
# Verify all seven published Table 1 slope/SE pairs against printed rounding.
checks = []
for name, term, b, se in [
    ("T1_1", "VA_nonwhite", 0.343, 0.032),
    ("T1_2", "VA_nonwhite", 0.280, 0.032),
    ("T1_3", "VA_nonwhite", 0.293, 0.033),
    ("T1_4", "VA_nonwhite", 0.232, 0.041),
    ("T1_5", "VA_nonwhite", 0.191, 0.040),
    ("T1_6", "VA_nonwhite", 0.277, 0.040),
    ("T1_7", "VA_black96", 0.327, 0.041),
    ("T1_7", "VA_Coloured96", 0.204, 0.047),
    ("T1_7", "VA_Indian96", -0.022, 0.059),
]:
    m = next(m for m in RESULTS if m["model"] == name)
    v = m["coefficients"][term]
    checks.append(
        {
            "model": name,
            "term": term,
            "published_b": b,
            "computed_b": v["b"],
            "published_se": se,
            "computed_se": v["se"],
            "b_matches_rounding": abs(v["b"] - b) < 0.0005,
            "se_matches_rounding": abs(v["se"] - se) < 0.0005,
        }
    )
(ROOT / "published-comparison.json").write_text(json.dumps(checks, indent=2))
manifest = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "files": [
        {
            "file": str(p.relative_to(ROOT)),
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(
            list((ROOT / "original").glob("*"))
            + list((ROOT / "stata-original").glob("*"))
        )
    ],
}
(ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(
    "Table 1 roundings:",
    all(q["b_matches_rounding"] and q["se_matches_rounding"] for q in checks),
)
for name, term in [
    ("T1_5", "VA_nonwhite"),
    ("T4_6", "VA_nonwhite:seatshare"),
    ("T4_7", "VA_nonwhite:seatshare"),
    ("T4_fully_interacted", "VA_nonwhite:q3:Eskom"),
    ("T2_D_night_baseline", "VA_nonwhite"),
    ("T2_D_night92_baseline", "VA_nonwhite"),
]:
    m = next(m for m in RESULTS if m["model"] == name)
    print(name, m["n"], term, m["coefficients"][term])
