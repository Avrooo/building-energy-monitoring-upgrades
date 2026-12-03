# Manuscript evidence map (V5)

| Manuscript topic | Source file(s) |
| --- | --- |
| Data eligibility and missing-data handling | `phase1/audit.csv`, `phase1b/qc.csv`, `final_validation/data_audit.csv`, `final_validation/deviations.md` |
| Reporting latency and energy partition, Figs. 4, 6, 7 | `phase1/oracle_check.csv`, `phase1b/summary.csv`, `closing_validation/oracle_grid_check.csv` |
| Temporal I (E26), Fig. 8 and Table 6 | `phase3_e26/primary_comparison.csv` |
| Temporal II, additional floors, independent sites (E27–E29), Fig. 8 and Table 6 | `final_validation/comparison_summary.csv`, `final_validation/unit_comparisons.csv`, `final_validation/parts/*_events.csv.gz` |
| Mechanism decomposition and duration comparison, Fig. 9 | `final_validation/comparison_summary.csv`, `closing_validation/timescale.csv` |
| Statistical contrasts and heterogeneity, Fig. 10 | `closing_validation/final_statistics.csv`, `closing_validation/leave_floor_out.csv`, `final_validation/unit_comparisons.csv` |
| Alarm budget and workload sensitivity, Fig. 11 | `final_validation/alarm_audit.csv`, `closing_validation/workload_matched.csv` |
| RTU physical applicability, Fig. 12 | `closing_validation/rtu_detection.csv`, `closing_validation/rtu_summary.csv`, `closing_validation/rtu_reference_audit.csv` |
| Operational response delay, Fig. 13 | `e35/delay_summary.csv`, `e35/unit_delay_summary.csv`, `e35/event_delay_results.csv.gz`, `e35/reconstruction_audit.csv` |

The E27–E29 event archives contain all original and stress scenarios; the primary paper comparisons use `group == original` and the four primary arms, excluding fusion. E35 uses only the primary original-event population. CSV `actionable`, `net`, `oracle` and E35 `R0`–`R60` fields are energies, not percentages. Most summary CSVs state percentages or fractions in their headers/README; E35 summaries are percent or percentage points. Gross and signed attribution are distinct outcomes. Refer to the associated protocol for exact aggregation and uncertainty conventions.
