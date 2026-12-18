# South Africa: representation and electrification, 1996–2001

Statistical replication and sensitivity analyses accompanying an SS112 country case study. This repository contains the actual municipal OLS, paired-tract fixed-effects, fully interacted distributor models, single-municipality deletion checks, and leave-one-province-out checks used in the paper. The directory names retain their original research-wave provenance. Paths have been made portable; the estimators are unchanged.

## Data and attribution

Kroth, Larcinese and Wehner (2015), *Replication data for: A better life for all? Democratization and electrification in post-apartheid South Africa*, Harvard Dataverse, version 1: https://doi.org/10.7910/DVN/EWW2GX.

Article: Kroth, Larcinese and Wehner (2016), *The Journal of Politics*, 78(3), 774–791: https://doi.org/10.1086/685451.

Original observations and Stata programs remain at the authors’ archive. `fetch_data.py` retrieves the exact archive, checks its SHA-256 against the analyzed version, and extracts the two required observation files. The raw data are not redistributed here. Availability or version changes cause the downloader to stop rather than silently replace observations.

## Reproduce

Use Python 3.11 or 3.12 in an isolated environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python run_analysis.py
python verify_reported_results.py
```

The Dataverse API returned HTTP 403 during the latest network check. If automatic retrieval is refused, download the original-format archive from the DOI page in your browser and run `python fetch_data.py --archive /path/to/dataverse_files.zip`. The same SHA-256 check applies. The complete analysis was rerun successfully against the preserved original observation files; the downloader was separately checked against the preserved original ZIP.

Committed JSON/CSV results allow inspection without installing dependencies. `verify_reported_results.py` checks the saved numerical claims; a full rerun regenerates estimates from the original data. Source programs include sample, design-rank, published-rounding and numerical validation checks. Two small published within-R² discrepancies remain documented in `table3-published-comparison.json`; agreement is not asserted for those entries.

## What is estimated

- Municipal outcome: 1996–2001 percentage-point change in household electricity use for lighting. Exposure: 1996 nonwhite adult-citizen share. Baseline model adjusts for province, initial unmet need, geography and socioeconomic measures; HC1 uncertainty uses residual t degrees of freedom.
- Paired model: 7,530 rows in 3,765 neighboring-tract pairs. Pair fixed effects and two-way municipality/border clustering account for shared comparison structure. Repeated tracts are not independent new observations.
- Heterogeneity: full slopes are reconstructed using coefficient covariance. The highest ANC category is above 75%, a fixed published interval, not an estimated threshold. The full Eskom-minus-municipal contrast is approximately 0.853, distinct from an increment-only interaction coefficient.
- Influence and province deletion ranges describe sensitivity of point estimates. They are not confidence intervals or causal identification tests.

These reproduce published observational associations and add bounded diagnostics. Post-transition baseline measurement, inherited confounding, nonrandom distributor assignment, sparse exposure support in the highest Eskom/ANC category, and aggregate outcomes limit causal interpretation. No individual voting preferences or systematic partisan favoritism are identified.

No course readings, assignment text, student papers, grading feedback, private communications, or credentials are included.
