# Source data and provenance

Download the original data from the following providers. Keep archives in the repository root with their original names. Do not unpack the CU-BEMS or RTU ZIPs manually; the scripts read their members. EnerNOC is locally extracted by the applicable scripts. Original source files are excluded from this release and `.gitignore` prevents accidental commits of the expected filenames.

| Dataset | Source | Required local files |
| --- | --- | --- |
| CU-BEMS | [Pipattanasomporn et al., Scientific Data (2020)](https://doi.org/10.1038/s41597-020-00582-3); [official dataset page](https://sgrudata.github.io/) | `2018Floor1.csv.zip`; `2019Floor1.csv.zip` through `2019Floor7.csv.zip` |
| EnerNOC 2012 commercial energy consumption | [Buildings Datasets catalogue](https://trynthink.github.io/buildingsdatasets/show.html?title_id=enernoc-2012-commercial-energy-consumption-data) | `csv-only.tar.gz` (100 site CSV members under `csv/`) |
| LBNL FDD collection, rooftop units | [OEDI record](https://doi.org/10.25984/1881324); [LBNL data portal](https://faultdetection.lbl.gov/data/) | `LBNL_FDD_Data_Sets_RTU_all_3.zip` (simulated, experimental and field records; only physical records used in E30–E31) |

CU-BEMS 2018 Floor 1 is used for development and calibration. The 2019 files are used for temporal and additional-floor evaluation. Floor 6 of the supplied archive has a truncated final record and incomplete year coverage, explicitly handled in the processing and deviation record. Do not silently replace the input with a different version: record any changes in data provenance. Exact hashes of the supplied inputs are in `source_checksums.sha256`.

The EnerNOC values are magnitude-scaled. The code treats flagged, estimated and negative measurements as missing and converts five-minute interval energy to scaled power. Cross-site summaries average within-site fractions. No absolute pooled energy savings are reported.

The RTU archive's measured electric power and outdoor air temperature are used for the external applicability study. Normal and fault periods are not strictly matched operating trajectories. The source data's terms apply independently of any license chosen for this repository; consult the original providers before redistributing their data. The LBNL OEDI dataset is listed under CC BY 4.0. Source-data rights have not been exhaustively audited for redistribution, which is why raw archives and example trace CSVs are excluded.
