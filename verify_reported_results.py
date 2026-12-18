from pathlib import Path
import json

R = Path(__file__).resolve().parent


def read(f):
    return json.loads((R / f).read_text())


m = next(
    x
    for x in read("RESEARCH-WAVE-2/Services/model-results.json")
    if x["model"] == "T1_5"
)
p = next(
    x
    for x in read("RESEARCH-WAVE-3/Services/table3-models.json")
    if x["model"] == "T3_5"
)
assert abs(m["coefficients"]["VA_nonwhite"]["b"] - 0.1908053142749522) < 1e-7
assert abs(p["coefficients"]["VA_nonwhite_MN"]["b"] - 0.1597364948333) < 1e-7
c = read("RESEARCH-WAVE-3/Services/distributor-full-slope-contrasts.json")[3]
assert abs(c["b"] - 0.8532348678) < 1e-7
v = read("DRAFT-WAVE-2/analysis/Influence-results.json")["results"][
    "Q4 Eskom minus municipal full slope"
]
assert (
    round(v["leave_one_out_min"], 3) == 0.783
    and round(v["leave_one_out_max"], 3) == 0.907
)
pr = read("RESEARCH-WAVE-3/Allocation-mechanism/Province-sensitivity-results.json")[
    "omit_province"
]
values = [x["contrast"] for x in pr.values()]
assert round(min(values), 3) == 0.764 and round(max(values), 3) == 0.909
print("All headline estimates and sensitivity ranges agree with the paper.")
