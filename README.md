# Replication Package: United States Federal Emergency Procurement Politics

Replication code, figures, and summary results for **"Where Politics Stops at the Contracting Desk? Distributive Politics, Geographic Leakage, and Administrative Insulation in United States Federal Emergency Procurement, FY2012–FY2026."**

The master panel contains 53,679 new prime contract awards totaling $140.01 billion, with obligations between $250,000 and $25 million, across United States federal fiscal years 2012–2026. All paths below are relative to the root of this repository.

## Data provenance

- **USAspending.gov.** Prime contract award summaries come from the public [USAspending API](https://api.usaspending.gov) ([USAspending](https://www.usaspending.gov)). The panel combines all new contract awards by the Federal Emergency Management Agency (FEMA) and the Forest Service with awards carrying Disaster Emergency Fund codes. A separate download without the $25 million upper bound measures the excluded awards. The included `data/input/def_codes.json` lists the funding codes. The included `data/input/research_awards_fy2022_fy2026.parquet` preserves the 15,821 Disaster Emergency Fund awards from fiscal years 2022–2026, retaining the public fields used in the analysis.
- **OpenFEMA.** County disaster declarations come from [Disaster Declarations Summaries](https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2), and grant obligations come from [Public Assistance Funded Projects Details](https://www.fema.gov/openfema-data-page/public-assistance-funded-projects-details-v2).
- **NOAA Storm Events.** Property damage, crop damage, and event counts come from the [NOAA National Centers for Environmental Information Storm Events Database](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/). Script 13 downloads the latest annual detail files and aggregates them to states and fiscal years.
- **Census.** Congressional district and county boundaries come from [Census TIGER/Line shapefiles](https://www2.census.gov/geo/tiger/), together with [relationship files](https://www2.census.gov/geo/docs/maps-data/data/rel2020/cd-sld/), [2024 Gazetteer ZIP Code Tabulation Area coordinates](https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/), and the [2024 county adjacency file](https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2024.txt). Recipient addresses reported on public awards were geocoded with the [Census batch geocoder](https://geocoding.geo.census.gov/geocoder/locations/addressbatch); the cached results are included as `data/recipient_geocodes.csv`.
- **Election data.** The included `data/external/us_county_results_long.parquet` is a harmonized file of public election returns. Its `source` column identifies the origin of each record: the [MIT Election Data and Science Lab](https://electionlab.mit.edu/data), [OpenElections](https://openelections.net/), state election offices, and other compilations. The pipeline aggregates House general-election returns to congressional districts and presidential returns to states.
- **Congress and governors.** Legislative terms come from [unitedstates/congress-legislators](https://github.com/unitedstates/congress-legislators). Historical committee assignments are eight archived snapshots from that project, one per Congress from the 112th through the 119th, included in `data/external/`. Governor parties come from [Wikidata](https://www.wikidata.org/); the archived extract is `data/external/us_governors_wikidata_2011_2026.json`.
- **Consumer prices.** The annual Consumer Price Index values used for the constant-dollar sensitivity check are recorded directly in `scripts/13_run_robustness_checks.py`; the underlying series is the [Bureau of Labor Statistics Consumer Price Index](https://www.bls.gov/cpi/).

The source data were collected in December 2026. Public databases change as records are revised, so new downloads may differ slightly from the archived results.

## Contents

| Path | Contents |
|---|---|
| `scripts/` | Downloading, panel construction, estimation, and figure scripts |
| `outputs/` | Summary estimates and audit tables |
| `figures/` | Figures 1 and 2 |
| `data/` | Small archived public inputs, plus the location for downloaded data |

## Replication steps

Run all commands from the root of the repository.

### 1. Install dependencies

Use Python 3.13. The geographic scripts load the DuckDB spatial extension, which may be downloaded automatically on first use.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/reference data/external outputs figures
```

### 2. Download contract awards

```bash
python scripts/04_pull_fy2012_fy2026_panels.py
python scripts/15_pull_above_25m_counts.py
```

Script 04 downloads awards between $250,000 and $25 million into `data/usaspending/`. Script 15 downloads awards of at least $250,000 without an upper bound into `data/usaspending_above25m/`. Neither requires an API key. Both skip files that already exist.

### 3. Download disaster, congressional, Census, and election files

Download the following OpenFEMA datasets as CSV files and save them under the names shown:

- [Disaster Declarations Summaries](https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2) → `data/external/DisasterDeclarationsSummaries.csv`
- [Public Assistance Funded Projects Details](https://www.fema.gov/openfema-data-page/public-assistance-funded-projects-details-v2) → `data/external/PublicAssistanceFundedProjectsDetails.csv`

The harmonized election returns, including MIT Election Data and Science Lab returns, are already included, as are the governor extract, committee snapshots, and recipient geocodes.

Download the congressional and Census files:

```bash
cd data/external
curl -fLO https://unitedstates.github.io/congress-legislators/legislators-current.json
curl -fLO https://unitedstates.github.io/congress-legislators/legislators-historical.json
curl -fLO https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2024.txt
cd ../reference
curl -fLO https://www2.census.gov/geo/tiger/TIGER2010/CD/111/tl_2010_us_cd111.zip
curl -fLO https://www2.census.gov/geo/tiger/TIGER2013/CD/tl_2013_us_cd113.zip
curl -fLO https://www2.census.gov/geo/tiger/TIGER2015/CD/tl_2015_us_cd114.zip
curl -fLO https://www2.census.gov/geo/tiger/TIGER2017/CD/tl_2017_us_cd115.zip
curl -fLO https://www2.census.gov/geo/tiger/TIGER2019/CD/tl_2019_us_cd116.zip
curl -fLO https://www2.census.gov/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip
curl -fLO https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_zcta_national.zip
for f in tab20_cd11820_county20_natl.txt tab20_cd11820_zcta520_natl.txt tab20_cd11920_county20_natl.txt tab20_cd11920_zcta520_natl.txt; do
  curl -fLO "https://www2.census.gov/geo/docs/maps-data/data/rel2020/cd-sld/$f"
done
for st in 01 02 04 05 06 08 09 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 44 45 46 47 48 49 50 51 53 54 55 56; do
  curl -fLO "https://www2.census.gov/geo/tiger/TIGER2022/CD/tl_2022_${st}_cd118.zip"
  curl -fLO "https://www2.census.gov/geo/tiger/TIGER2024/CD/tl_2024_${st}_cd119.zip"
done
cd ../..
```

To repeat recipient geocoding, first save or remove `data/recipient_geocodes.csv`, then run `python scripts/02_geocode_recipient_addresses.py`. Otherwise, that script retains the archived cache.

### 4. Build the analysis panels

```bash
python scripts/05_build_political_election_fema_panel.py
python scripts/06_build_geo_crosswalks.py
python scripts/06b_build_zcta_and_geocode_cd_lookup.py
python scripts/07_build_master_award_panel.py
python scripts/07_build_master_award_panel_v2.py
python scripts/12_build_upstream_and_state_politics.py
```

- **05** builds House membership, committee, election, disaster, and county-adjacency tables.
- **06** and **06b** build county, ZIP Code Tabulation Area, and geocoded-address crosswalks to historical congressional districts. Both extract the Census archives as needed.
- **07** combines the award downloads and assigns place-of-performance and recipient districts. The second script cleans funding-code classifications and assigns exact congressional and presidential boundaries.
- **12** builds the state political panel and estimates the upstream analysis of disaster declarations and Public Assistance. Run it before **08**, which uses that panel.

### 5. Estimate the models and draw the figures

```bash
python scripts/08_run_design_a_v2.py
python scripts/09_run_design_b_v2.py
python scripts/10_run_design_c_v2.py
python scripts/11_run_design_d_v2.py
python scripts/13_run_robustness_checks.py
python scripts/13b_extra_checks.py
python scripts/16_administration_and_sensitivity_checks.py
python scripts/14_make_figures.py
```

| Script | Analysis | Manuscript exhibits |
|---|---|---|
| 07 | Master panel and descriptive audit | Table 1, Section 3 |
| 08 | Within-district fixed effects and state political actors | Tables 2 and 3 |
| 09 | Party turnover, White House switches, close-election regression discontinuity | Table 4 |
| 10 | Award-level contracting discretion, parent contract vehicles, local-area set-asides | Table 5 |
| 11 | Contiguous county-border comparisons | Table 6, Figure 2 |
| 12, 13 | Upstream models; Poisson models and robustness checks, including NOAA hazard controls | Tables 2, 3, and 7; Section 6 |
| 13b | Additional within-administration and sensitivity checks | Section 5.2 |
| 16 | Administration interactions, switching estimators, Forest Service product-code split, models without disaster controls, awards above $25 million | Tables 2 and 4A; Sections 3.1, 5.1, 5.2, and 6 |
| 14 | Coefficient and equivalence-bound plot; county-border timing plot, drawn from reported estimate values recorded in the script | Figures 1 and 2 |

### 6. Compare results

The summary JSON and CSV files in `outputs/` can be read without running the pipeline. After a full run, compare regenerated summaries with the committed versions using `git diff -- outputs`. Downloaded files and intermediate parquet panels are excluded from version control.
