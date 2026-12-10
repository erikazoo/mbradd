# final_code_report

Medicare Billing Risk and Anomaly Detection Dashboard, DATA 4991, Fall 2026.

## Project overview

This project looks for unusual billing patterns in the CMS Medicare Physician and Other Practitioners by Provider and Service dataset for 2024. Each record is one provider (NPI), one HCPCS code and one place of service. Every record is compared with a peer group of similar records, and three methods score how unusual it is: a robust Z-score baseline, Isolation Forest and DBSCAN. The results of the methods are compared, a sample of flagged records is reviewed manually, and the results are shown in a Power BI dashboard.

A flagged record is a record worth a closer look. It is not evidence of fraud.

The methods and results are described in detail in `Final_Report.pdf`.

## Folder structure

```
final_code_report/
├── README.md
├── Final_Report.pdf                     final report
├── single_file_setup/
│   ├── master_file.py                   runs the whole pipeline
│   ├── common_setup.py                  cleaning, features, peer groups, robust Z-scores
│   ├── baseline.py                      robust Z-score baseline
│   ├── Isolation_Forest.py              Isolation Forest, one model per peer group
│   ├── dbscan_full_func.py              DBSCAN, one model per Level 1 peer group
│   ├── method_comparison.ipynb          comparison of the three methods, manual review sample, overlap file
│   ├── baseline_results.ipynb           baseline experiments (coverage, group size, thresholds)
│   ├── feature_comparison.ipynb         feature experiments (feature sets, payment-to-allowed ratio)
│   └── mrs_final.csv                    final manual review results
└── manual_review/
    ├── manual_review_sample.csv         records selected for review
    ├── manual_review_sample_filled.csv  completed review sheet
    ├── review_helper.py                 adds helper columns for reviewers
    ├── manual_review_with_helpers.csv   review sheet with helper columns
    ├── mr_output.tsv                    output of review_helper.py
    └── manualreviewgraph.ipynb          reviewer agreement and figure
```

Earlier experiments, such as the Isolation Forest feature and hyperparameter tests and DBSCAN tuning, are in `../training_tuning_optimization/`.

## Dependencies

Python 3.10 or newer and the following packages:

```
pip install pandas numpy pyarrow scikit-learn matplotlib jupyter
```

The dataset has about 9.8 million records, so the pipeline needs several GB of memory.

## Setup

1. Clone the repository.
2. Download the 2024 dataset from CMS:
   https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service/data
3. Save the file in `single_file_setup/` as `medicare_2024.parquet`. A CSV file also works with the pipeline.

Do not save the raw file inside `single_file_setup/data/`. `master_file.py` deletes this folder at the start of every run.

## Data preparation

`common_setup.py` prepares the data for all three methods:

1. Loads the columns needed from the raw file (9,781,673 records).
2. Removes records where the provider country is not US, total services are lower than total beneficiaries, beneficiary-day services are higher than total services, or the Medicare allowed amount is zero. 9,781,161 records remain, and each gets a `row_id`.
3. Computes four features on a log scale: standardized Medicare payment (`log_pay`), number of beneficiaries (`log_benes`), services per beneficiary (`srvcs_per_bene`), and submitted charge divided by the allowed amount (`markup`).
4. Assigns each record to the first peer group with at least 100 records: (1) provider type, HCPCS code and place of service, (2) HCPCS code and place of service, (3) HCPCS code. Level 2 and 3 groups include all records with the same keys. Records without a large enough group at any level are not scored (0.78%).
5. Computes the robust Z-score of each feature within the peer group: (x - median) / (1.4826 × MAD), using 1.2533 × the mean absolute deviation when MAD is 0.

## Execution steps

Run all commands from `single_file_setup/`.

1. Run the pipeline:

   ```
   python master_file.py medicare_2024.parquet
   ```

   This runs `common_setup.py`, `baseline.py`, `dbscan_full_func.py` and `Isolation_Forest.py` in order.

2. Open the notebooks in Jupyter from the same folder and run each one from top to bottom:

   - `method_comparison.ipynb` uses the outputs of all three methods.
   - `baseline_results.ipynb` and `feature_comparison.ipynb` use the outputs of `common_setup.py` and the raw file. `baseline_results.ipynb` builds the peer files for minimum group sizes 30 and 50 if they are missing.

The files in `manual_review/` contain the results of the manual review and do not need to be rerun.

## Expected outputs

The pipeline and notebooks write the following files in `single_file_setup/`:

- `data/processed/features.parquet` (common_setup.py): record ID, NPI, provider type, HCPCS code, place of service and the four features.
- `data/processed/peers_100.parquet` (common_setup.py): peer level (0 = not scored, 1 to 3), peer group ID and size, and the robust Z-score of each feature.
- `data/baseline_output.parquet` (baseline.py): score, flag, risk tier and the features that caused the flag.
- `data/processed/isolation_forest_full_anomaly_ranking.csv` (Isolation_Forest.py): raw anomaly score, percentile within the peer group, peer level and group size.
- `data/dbscan_results.csv` (dbscan_full_func.py): cluster label (-1 = noise) and distance to the 10th nearest neighbor.
- `data/processed/model_overlap.csv` (method_comparison.ipynb): records in the top 1% of at least one method, with each method's rank and flags for the top 1% overall and within peer groups.
- `manual_review_sample.csv` (method_comparison.ipynb): the 50 records selected for manual review.

All outputs are linked by `row_id`. The DBSCAN output is linked on NPI, HCPCS code and place of service.

## Configuration

Robust Z-score baseline (`baseline.py`): minimum peer group size 100; a record is flagged if one feature has z > 10 or two or more features have z > 3.5, counting only values above the peer median; risk tiers among flagged records are Low (bottom 50%), Medium (next 35%) and High (top 15%).

Isolation Forest (`Isolation_Forest.py`): one model per peer group, minimum group size 100, n_estimators = 200, max_samples = "auto", max_features = 1.0, contamination = "auto", bootstrap = False, random_state = 42.

DBSCAN (`dbscan_full_func.py`): one model per Level 1 group (provider type, HCPCS code and place of service) with at least 100 records, features scaled with RobustScaler, eps = 0.9, min_samples = 10. The score is the distance to the 10th nearest neighbor.

Random seeds in the notebooks: Spearman correlation and feature correlations use a random sample of 500,000 records (random_state = 0); the manual review sample uses random_state = 42.

## Evaluation procedure

`method_comparison.ipynb` compares the three methods by rank, using each method's raw score: the baseline score, the Isolation Forest raw score (-score_samples) and the DBSCAN neighbor distance.

1. Top 1% sets are selected in two ways: within each peer group (k = ceil(0.01 × group size) records per group, ties included), which is the main comparison, and among all eligible records.
2. Overlap between two sets is measured with the Jaccard index, |A and B| / |A or B|, and compared with the overlap expected if the methods selected records independently at random (0.50% for the overall top 1%).
3. Spearman rank correlation is computed on a random sample of 500,000 records.
4. The baseline and Isolation Forest are compared on the 9,704,467 records both methods scored. All three methods are compared on the 9,098,095 Level 1 records scored by all of them.
5. A sample of 50 records from eight groups (flagged by all methods, by one method only, below their peers, Mass Immunizer records, fallback groups) was reviewed manually. Reviewers saw the feature values, peer medians, Z-scores and each method's rank, and marked each record as yes, no or unclear for a closer look.

## Power BI dashboard

The dashboard is built in Power BI Desktop from the pipeline outputs. It reads `data/processed/model_overlap.csv` through Get Data > Text/CSV. After the pipeline and `method_comparison.ipynb` are rerun, the dashboard is updated with Refresh.


## Limitations

- DBSCAN scores Level 1 groups only, so records in fallback groups are compared for the baseline and Isolation Forest only.
- Isolation Forest and DBSCAN are fitted separately in each peer group, so their raw scores are not on a common scale across groups. This is why the main comparison uses the top 1% within each peer group.
- The baseline is sensitive to peer groups with almost no variation (for example, vaccine providers), where a small MAD turns a small difference into a large Z-score.
- The manual review sample was not drawn at random from all records and reviewers could see each method's rank, so it supports an exploratory comparison only.
