# Data and code for "ATBIF: An insider threat detection framework based on graph neural network and surprise-based alert selection"

## Names used in the files
| In the article | In the files |
|---|---|
| Surprise-based selection (SBS) | Q18 |
| SBS without the temporal step / without the count signal | Q18_no_time / Q18_no_counts |
| Equal ranking | Q09 |
| Reserved places | Q13 |
| Average of scores | Average |
| Maximum rule / increase rule | Rule_max / Rule_z |
| Adaptive score | SABM |
| Main types of insider | K1, K2 (removable storage, colleagues' computers); U1, U2 (cloud upload, mail forwarding) |
| Further types | N types |
| Harmless changes | B types |

## Folders
- `code/q18.py`: the selection rule. It needs only NumPy and pandas.
- `code/`: the scoring pipeline, the comparison rules and the local versions of ISFL-AE and BRITD.
- `test1/`: protocol, amendment, generator, locked daily selections, lists of simulated insiders and results of the confirmation test.
- `test2_repeat/`: the same for the repeat.
- `posthoc/`: plan, code and results of the second training and the further checks (Section 5.5 of the article and its supplement), made after the results were known. In `summary.csv`, "SBS" and "Sum of surprises" follow the names in the article. `scores` files are left out because of their size (about 2.4 GB).
- `generator_checks/`: the three later draws of simulated insiders (Section 5.5.4 of the article): plan, locks, code, opened lists, daily selections of five rules and results. F = standard settings, H = half amounts, V = 50% variation. `RUN_LOG.txt` records that one cohort was scored again after the computer ran out of memory.
- `cert_variation/`: results for CERT r4.2 and r5.2 with added variation.

## What is not included
The CERT insider threat dataset is available from Carnegie Mellon University (https://doi.org/10.1184/R1/12841247.v1). The activity files of the simulated cohorts are derived from release r6.2 and are left out because of their size (about 150 MB). `CODES.txt` holds their checksums. The random numbers behind the lists were hidden by design and were not kept, so the generator gives new insiders and not the same ones. The lists of insiders and the daily selections, from which the results of the two tests and the three later draws can be recalculated, are included.

## Notes
- In `test1`, ties under `Rule_max` were broken by an ATBIF score. The article uses corrected values. They are described there.
- The lists were created and held by the AI assistant that ran the analysis. The tests were not independently blinded.
- Paths inside the scripts refer to the original computer and must be changed before use.
- To recalculate the results of the first test, put `decisions1.csv` to `decisions8.csv` and the two `SEALED` files in place and run `python evaluate_test.py DECISIONS_DIR SEALED_DIR OUT_DIR`.

- `missing_type_test/`: locked test of 30 December 2026 with a type of misuse missing from the labelled examples (Section 5.5.3 of the article and Section S3.4 of its supplement). `PLAN.md` and the code were locked before the insiders existed (`LOCK.txt`), the selections before the list was opened (`SELECTIONS_LOCK.txt`). `RESULT.txt` and `results/` hold the results; `RUN_LOG.txt` records two incidents during the run.
- `gnn_test/`: locked test of 30 December 2026 of what the graph neural network and SBS each add (Section 5.5.2 of the article and Section S3.3 of its supplement). `exploratory/` holds the earlier comparison on opened data that suggested the direction. `LOCK.txt` was written before the insiders existed and `SELECTIONS_LOCK.txt` before the list was opened. `full.py` and `nognn.py` score with and without the 64 GNN values.
