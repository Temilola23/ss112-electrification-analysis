from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]
P = R / "DRAFT-WAVE-2/analysis"
data = R / "RESEARCH-WAVE-2/Services/stata-original/dataverse_dataset_MN_2015-12-10.dta"
a = pd.read_stata(data, convert_categoricals=False)
a["Eskom"] = 1 - a.munidist
X = pd.DataFrame({"Intercept": np.ones(len(a)), "franchise": a.VA_nonwhite})
for q in [1, 2, 3]:
    X[f"q{q}"] = (a.seatshare_q == q).astype(float)
    X[f"franchise:q{q}"] = a.VA_nonwhite * X[f"q{q}"]
for col in [
    "noel1996",
    "distance_grid_km",
    "distance_road_km",
    "slope_mean",
    "elevation_mean",
    "h96",
    "density96",
    "noschool96",
    "lowincome96",
    "median1996",
]:
    X[col] = a[col]
X = pd.concat(
    [X, pd.get_dummies(a.Province, prefix="province", drop_first=True, dtype=float)],
    axis=1,
)
for col in list(X.columns):
    X[col + ":Eskom"] = X[col] * a.Eskom
names = list(X.columns)
x = X.to_numpy(float)
y = a.D_El_light.to_numpy(float)
s = np.sqrt((x * x).sum(0))
z = x / s
b, _, rank, _ = np.linalg.lstsq(z, y, rcond=None)
u = y - z @ b
A = np.linalg.inv(z.T @ z)
h = np.einsum("ij,jk,ik->i", z, A, z)
assert rank == 52 and h.max() < 1 - 1e-8
old = json.loads(
    (R / "RESEARCH-WAVE-3/Services/fully-interacted-municipal-model.json").read_text()
)
assert names == old["names"]
assert np.max(np.abs(b / s - np.array(old["coef"]))) < 1e-6
critical = json.loads(
    (R / "RESEARCH-WAVE-3/Services/distributor-full-slope-contrasts.json").read_text()
)[3]
tcrit = (critical["hi95"] - critical["b"]) / critical["se"]
V1 = A @ (z.T @ ((u * u)[:, None] * z)) @ A * len(a) / (len(a) - rank)
V3 = A @ (z.T @ (((u / (1 - h)) ** 2)[:, None] * z)) @ A
terms = {
    "Eskom Q4 full slope": {
        "franchise": 1,
        "franchise:q3": 1,
        "franchise:Eskom": 1,
        "franchise:q3:Eskom": 1,
    },
    "Municipal Q4 full slope": {"franchise": 1, "franchise:q3": 1},
    "Q4 Eskom minus municipal full slope": {
        "franchise:Eskom": 1,
        "franchise:q3:Eskom": 1,
    },
}
report = {
    "plan": "Influence-analysis-plan.md",
    "n": len(a),
    "rank": int(rank),
    "df": len(a) - int(rank),
    "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
    "max_hat_diagonal": float(h.max()),
    "minimum_one_minus_h": float((1 - h).min()),
    "all_single_deletions_preserve_rank": bool(np.all(h < 1 - 1e-8)),
    "max_abs_baseline_coefficient_difference": float(
        np.max(np.abs(b / s - np.array(old["coef"])))
    ),
    "critical_value_t747_from_verified_model": float(tcrit),
    "results": {},
}
rows = []
for label, w in terms.items():
    c = np.array([w.get(k, 0) for k in names]) / s
    point = float(c @ b)
    shift = (z @ A @ c) * u / (1 - h)
    loo = point - shift
    checks = []
    for i in set([int(loo.argmin()), int(loo.argmax())]):
        keep = np.arange(len(a)) != i
        Q, T = np.linalg.qr(z[keep], mode="reduced")
        br = np.linalg.solve(T, Q.T @ y[keep])
        delta = abs(float(c @ br) - loo[i])
        checks.append(
            {"omitted_row": i, "identity_minus_direct_qr_abs_difference": float(delta)}
        )
        assert delta < 1e-7

    def interval(V):
        se = float(np.sqrt(c @ V @ c))
        return {
            "b": point,
            "se": se,
            "lo95": point - tcrit * se,
            "hi95": point + tcrit * se,
        }

    report["results"][label] = {
        "HC1": interval(V1),
        "HC3": interval(V3),
        "leave_one_out_min": float(loo.min()),
        "leave_one_out_max": float(loo.max()),
        "max_abs_shift": float(abs(shift).max()),
        "omitted_row_at_largest_shift": int(abs(shift).argmax()),
        "direct_qr_extrema_checks": checks,
    }
    for i, v in enumerate(loo):
        rows.append(
            {
                "estimand": label,
                "omitted_row_zero_based": i,
                "estimate": float(v),
                "change_from_full": float(v - point),
                "leverage": float(h[i]),
            }
        )
assert (
    abs(
        report["results"]["Q4 Eskom minus municipal full slope"]["HC1"]["se"]
        - critical["se"]
    )
    < 1e-7
)
pd.DataFrame(rows).to_csv(P / "all-single-deletion-estimates.csv", index=False)
(P / "Influence-results.json").write_text(json.dumps(report, indent=2) + "\n")

print(json.dumps(report, indent=2))
