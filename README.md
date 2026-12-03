# Physics-informed evaluation of metering and detection upgrades for building energy conservation

Research software and derived results supporting the manuscript prepared for *Energy and Buildings* (V5, including the response-delay investigation E35).

## Scope

The study quantifies the potential energy remaining for intervention after a monitoring notification. It separates the waiting time for the first affected report from the additional monitoring gap, and compares finer reporting and enhanced detection on identical controlled positive-load disturbances. It does **not** demonstrate actual energy savings or propose a universally superior detector.

The main analysis uses one-minute CU-BEMS circuit measurements (84 eligible circuits across seven floors of one building) and five-minute scaled EnerNOC site measurements (100 independent sites). ORNL experimental and LBNL field RTU records are used for a supplementary applicability assessment. Synthetic excess-load profiles are not physical equipment faults.

## Quick start: check the paper's results

Use Python 3.13 or an environment compatible with the versions in `requirements.txt`. From the repository root:

```bash
python -m venv .venv
# Activate the environment: Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/verify_results.py
python e35/summarize.py
```

The verification script checks the primary event counts, four-arm pairing, archived contrasts, workload-cap compliance, E35 monotonicity and agreement with the original duration-specific results. It needs no external measurements. The E35 summary script regenerates the delay tables and heatmap from the included event records. These checks verify archived outputs, not an independent end-to-end rerun of model training and event generation.

## Repository structure

| Folder | Contents and role |
| --- | --- |
| `phase1/`, `phase1b/` | Initial physical benchmark, development scenarios, model and data-quality sensitivity |
| `phase2/`, `phase2b/`, `novelty_gate/` | Exploratory decision and metric comparisons, including negative results |
| `fairness_gate/` | Causal monthly notification allowance and workload/metric audit |
| `phase3_e26/` | January–February 2019 temporal validation with frozen 2018 models and thresholds |
| `e26_robust/` | Exploratory fusion and EWMA investigation |
| `final_validation/` | E27–E29: March–December temporal, additional-floor and 100-site evaluation; per-unit results |
| `multiscale_audit/` | Exploratory multiscale detector comparison, including unsuccessful variants |
| `closing_validation/` | E30–E34: RTU applicability, physical timescale check, workload sensitivity, final statistics |
| `e35/` | Fixed response-delay sensitivity, event-level records, summary tables, bootstrap intervals, Figure 13 |
| `figures/` | Figures 1–13 used by V5 |
| `figure_scripts/` | Figure generation and worked replay code |
| `docs/` | Data acquisition, reproduction instructions, file map, release checklist |
| `tests/` | Archive-level scientific consistency checks |

Historical protocols and development/negative results are retained to make the study's decisions traceable. The final manuscript does not claim automatic upgrade selection, consistent metric misranking or detector superiority.

## Principal results

At immediate response and a common permitted notification cap of 0.5/day/unit, the short-event meter-minus-detector opportunity contrasts are approximately +5.94, +8.89 and +8.12 percentage points for E27, E28 and E29. The E29 contrast is positive at 97 of 100 sites; contextual detection can be preferable for longer events in CU-BEMS, but the standalone EnerNOC comparison does not establish a universal long-event detector advantage. The detector upgrades are different interventions across data families. At 30 minutes of assumed response delay, the short-event contrasts fall to about +0.73, +1.40 and +1.20 percentage points, respectively. At 60 minutes, all short-event intervention opportunities are zero by construction. See `closing_validation/final_statistics.csv` and `e35/delay_summary.csv` for exact numbers.

## Input data and reproducibility

The original third-party archives are **not included**. Follow [DATA.md](docs/DATA.md) for the source URLs, required filenames and SHA-256 checksums of the inputs used. [REPRODUCE.md](docs/REPRODUCE.md) explains the original scripts, ordering, cache behavior and known limitations. [RESULTS_MAP.md](docs/RESULTS_MAP.md) identifies the manuscript evidence files. The original source data must retain their own attribution and terms. The derived outputs contain synthetic-event evaluation records and statistical summaries, not the complete raw time series.

## Citation and release

See `CITATION.cff` for provisional citation metadata. Before the first public release, confirm all creators, publication permissions and the software license with the research team. The package does not assign a new license to third-party data. After creating the GitHub release, archive that exact version in Zenodo and cite its version-specific DOI. See [RELEASE.md](docs/RELEASE.md).

## Limitations

- The controlled event population is synthetic; measured power backgrounds are not verified fault-free. RTU power notifications do not prove fault-specific excess energy or successful intervention.
- Same permitted notification budget does not imply equal realized workloads. Workload-matched subsets are retrospective; notification counts on background data are not verified false-positive rates.
- E28 floors share one building; E29 uses scaled site data and different detector inputs/objectives. No universal long-event advantage is established.
- E35 uses assumed fixed response delays, not measured operator response times. It extends the already evaluated original-event populations; delayed signed attribution and stress scenarios were not recomputed.
- Bootstrap intervals are pointwise and conditional on the fitted models and scenario distributions. They are not a guarantee of performance in new buildings.
