# Representation and electricity use in South Africa, 1996–2001

This repository contains the statistical analysis accompanying an SS112 paper on voting rights and household electricity use after apartheid. It reproduces the municipal and neighboring-tract comparisons in Kroth, Larcinese and Wehner (2016), then examines how the distributor comparison responds to influential observations and province exclusions.

## Research question

Did municipalities with larger shares of newly enfranchised citizens experience greater growth in household electricity use for lighting? Did that relationship differ between Eskom and municipal distributors, particularly in ANC strongholds?

The outcome is the percentage-point change from 1996 to 2001 in households using electricity as their main lighting source. The political exposure is the 1996 nonwhite share of adult citizens, used as a proxy for newly enfranchised voters. Electricity use measures a specific material living condition; it does not measure service reliability or affordability.

## Data

The two original observation files come from [Kroth, Larcinese and Wehner’s replication archive](https://doi.org/10.7910/DVN/EWW2GX), version 1, deposited in Harvard Dataverse in 2015. The [2016 article](https://doi.org/10.1086/685451) provides the published specifications and findings.

The municipal file contains 799 observations. The paired file contains 7,530 rows representing 3,765 neighboring-tract pairs. Some tracts appear in multiple pairs, so these rows are not 7,530 independent tracts.

Raw data remain in the authors’ archive. `fetch_data.py` retrieves the original-format ZIP and checks its SHA-256 before extracting the required files. A browser-downloaded copy can be supplied with `--archive`. The raw files are excluded from this repository.

## Models and results

| Analysis | Specification | Result used in the paper |
|---|---|---|
| Municipal comparison | OLS with province indicators and baseline need, geography and socioeconomic controls; HC1 standard errors with residual t inference | Slope 0.191; 95% interval 0.112–0.270 |
| Neighboring-tract comparison | Pair fixed effects and baseline controls; two-way clustering by municipality and municipal border | Slope 0.160; 95% interval 0.052–0.268 |
| Distributor comparison | Fully interacted municipal model; full franchise slopes reconstructed with their covariance | Above 75% ANC representation: Eskom 1.037, municipal 0.184; difference 0.853, 95% interval 0.443–1.264 |
| Individual-observation sensitivity | Delete each municipality in turn | Eskom–municipal difference ranges from 0.783 to 0.907 |
| Geographic sensitivity | Delete each province in turn and rebase province indicators | Eskom–municipal difference ranges from 0.764 to 0.909 |

Slopes express percentage points of lighting-use growth per one percentage point of enfranchised share. For example, the municipal slope associates a ten-point difference in enfranchised share with 1.91 points greater lighting-use growth. The deletion ranges are ranges of point estimates, not confidence intervals.

The first two results support the paper’s expectation of greater gains in areas with larger newly represented electorates. The stronger Eskom relationship in ANC strongholds is a secondary result: 98 of the 170 Eskom municipalities in the highest ANC category have enfranchisement shares of at least 99%, restricting interpretation of a large hypothetical exposure change. ANC categories use fixed published intervals; the 75% boundary is not an estimated tipping point.

These are observational associations. The 1996 baseline follows the political transition, distributor assignment reflects inherited conditions, and aggregate results do not identify individual voting responses. The sensitivity checks show that the reported contrast survives these specific exclusions; they do not resolve those design limits.

## Run the analysis

Python 3.12 was used for the latest full rerun. Create an isolated environment and install the dependencies:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python run_analysis.py
python verify_reported_results.py
```

The Dataverse API returned HTTP 403 during the latest retrieval check. If automatic download is refused, download the original-format archive from the DOI page and use:

```sh
python fetch_data.py --archive /path/to/dataverse_files.zip
```

The same archive checksum is enforced for both routes. The complete analysis was rerun against the preserved original data; archive import was also tested. See `reproducibility-check.json`.

## Where to find the code

| File | Purpose |
|---|---|
| `RESEARCH-WAVE-2/Services/replicate_kroth.py` | Municipal models, published coefficient comparisons and data checks |
| `RESEARCH-WAVE-3/Services/paired_and_margins.py` | Paired fixed-effects models, clustered uncertainty and full distributor slopes/contrasts |
| `DRAFT-WAVE-2/analysis/influence_check.py` | HC3 comparison and individual-municipality deletions |
| `RESEARCH-WAVE-3/Allocation-mechanism/province_sensitivity.py` | Province exclusions |
| `verify_reported_results.py` | Assertions that the saved headline results match the paper |

Directory names retain their original research-workspace provenance. JSON and CSV outputs sit beside the scripts, so the results can be inspected without running the models. The scripts were made portable without changing their estimators.

The paired-model checks include independent coefficient and covariance calculations. Published slope and standard-error roundings agree; two small within-R² discrepancies are recorded in `table3-published-comparison.json`. The paper uses the preferred model’s within-R² of 0.080.
