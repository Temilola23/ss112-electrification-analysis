from pathlib import Path
import json
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[2]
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
y = a.D_El_light.to_numpy(float)


def fit(keep):
    xx = X.loc[keep, [k for k in X.columns if not k.startswith("province_")]].copy()
    prov = pd.get_dummies(
        a.loc[keep, "Province"].astype(str),
        prefix="province",
        drop_first=True,
        dtype=float,
    )
    xx = pd.concat([xx, prov], axis=1)
    for col in prov.columns:
        xx[col + ":Eskom"] = prov[col] * a.loc[keep, "Eskom"]
    xx = xx.loc[:, (xx.abs().sum() > 0)]
    nn = list(xx.columns)
    x = xx.to_numpy(float)
    s = np.sqrt((x * x).sum(0))
    z = x / s
    b, _, rank, _ = np.linalg.lstsq(z, y[keep], rcond=None)
    if rank != z.shape[1]:
        return {"design_full_rank": False, "rank": int(rank), "columns": z.shape[1]}
    weights = {"franchise:Eskom": 1, "franchise:q3:Eskom": 1}
    c = np.array([weights.get(k, 0) for k in nn]) / s
    cells = a.loc[keep & (a.seatshare_q == 3), "Eskom"].value_counts().to_dict()
    return {
        "design_full_rank": True,
        "n": int(keep.sum()),
        "rank": int(rank),
        "contrast": float(c @ b),
        "q4_cells_eskom_indicator": {str(k): int(v) for k, v in cells.items()},
    }


results = {
    "purpose": "Exploratory leave-one-province-out sensitivity; not a causal identification test",
    "baseline": fit(np.ones(len(a), dtype=bool)),
    "omit_province": {
        str(v): fit((a.Province != v).to_numpy()) for v in sorted(a.Province.unique())
    },
}
out = R / "RESEARCH-WAVE-3/Allocation-mechanism"
(out / "Province-sensitivity-results.json").write_text(
    json.dumps(results, indent=2) + "\n"
)
print(json.dumps(results, indent=2))
