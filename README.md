# Empirical Comparison of Supervised Learning Algorithms on Health and Neural Datasets

A small-scale replication of Caruana and Niculescu-Mizil (2006), *An Empirical Comparison of Supervised Learning Algorithms*, applied to four health and neural datasets. This was my final project for COGS 118A (Machine Learning Algorithms) at UC San Diego, Fall 2026.

The full write-up is in [`cogs118A_final_report.pdf`](cogs118A_final_report.pdf).

## Summary

I compared five classifiers on four UCI datasets, using 5-fold cross-validation for tuning across three train/test partitions. Two changes from the original paper:

1. **Group-aware splits.** Data from the same subject or time block never appears in both train and test.
2. **Clinical metrics.** I report sensitivity, specificity, and AUC alongside accuracy, and compare every model to a majority-class baseline.

**Main takeaway:** for medical data, how the data is split and which metrics are reported matter as much as the choice of classifier.

## Key findings

- **SVM had the best average rank (1.75)**, followed by random forest (2.50), gradient boosting (3.00), logistic regression (3.75), and KNN (4.00). This partly matches the original paper. On several datasets the models were within a percentage point of each other, so many ranks are close to ties.
- **CDC Diabetes:** every model scored about 86%, the same as the majority baseline. AUC was about 0.81, but sensitivity was only 3-12%, so most diabetic cases were missed.
- **BEED (EEG epilepsy):** nonlinear models reached about 99% accuracy, while logistic regression reached 81.5% (specificity 0.27). This dataset has no subject IDs, so leakage cannot be ruled out and these scores may be inflated.
- **Parkinson's speech:** with subject-level splits, all models were near chance (52-55%).
- **EEG Eye State:** with time-block splits, most models were only a few points above the 55% majority baseline, and logistic regression fell below it.

## Datasets

All datasets are from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/).

| Dataset | Rows used | Features | % positive | Groups | Majority baseline |
|---|---|---|---|---|---|
| CDC Diabetes Health Indicators | 5,000 (of 253,680) | 21 | 13.9 | none | 86.1% |
| BEED (Bangalore EEG Epilepsy) | 5,000 (of 8,000) | 16 | 75.0 | none | 75.0% |
| Parkinson's Speech (multiple sound types) | 1,040 | 26 | 50.0 | 40 subjects | 50.0% |
| EEG Eye State | 5,000 (of 14,980) | 14 | 44.9 | 50 time blocks | 55.1% |

Notes: CDC, BEED, and EEG were capped at 5,000 rows to keep grid searches feasible. I dropped the UPDRS column from the Parkinson's data because it leaks the label, and removed extreme artifact spikes from the EEG Eye State data.

## Methods

- **Models:** logistic regression (L2), KNN, SVM (RBF), random forest (300 trees), and histogram-based gradient boosting, all from scikit-learn, each in a pipeline with `StandardScaler`.
- **Tuning:** `GridSearchCV` with 5-fold CV on the training set only. Grids were kept small because of laptop compute limits.
- **Experimental design:** three train/test splits (20/80, 50/50, 80/20) with three random trials each, giving 9 runs per model per dataset (180 tuned runs in total). The test set was used once per run.
- **Group-aware folds:** Parkinson's is split by subject and EEG Eye State by contiguous time block, with folds built so each contains both classes.
- **Metrics:** accuracy, sensitivity, specificity, AUC, majority-class baseline, and train-test gap.

## Mean test accuracy (all 9 runs)

| Dataset | LogReg | KNN | SVM | RF | Boost |
|---|---|---|---|---|---|
| CDC | .861 | .859 | .861 | .863 | .865 |
| BEED | .815 | .995 | .996 | .994 | .993 |
| Parkinson's | .546 | .521 | .546 | .542 | .532 |
| EEG Eye State | .508 | .566 | .579 | .567 | .567 |

Per-split results, AUC, sensitivity, specificity, train-test gaps, and chosen hyperparameters are in the report and its appendix.

## Limitations

- CDC was subsampled from over 250,000 rows.
- The Parkinson's cohort is small (40 subjects).
- BEED has no subject IDs, so train/test leakage cannot be ruled out.
- Hyperparameter grids were small, and several selected values fall on the edge of the grid, so the true optimum may be outside the range I searched.
- Gradient boosting here is scikit-learn's histogram-based variant, not the AdaBoost-style boosting used in the original paper.
- No models were calibrated, unlike the original paper.
- Standard deviations across trials were often larger than the gaps between models on Parkinson's and EEG, so those rankings are essentially ties.

## Future work

Class weights or threshold tuning to raise sensitivity on CDC, more subjects for Parkinson's, frequency-band features for EEG, model calibration, and wider hyperparameter grids.

## Repository structure

```
.
├── README.md
├── report.pdf
├── notebook.ipynb        # main analysis (rename to match your file)
├── requirements.txt
└── figures/              # exported plots
```

## How to run

```bash
git clone <repo-url>
cd <repo-name>
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Download the four datasets from UCI (links in the report's references) and place them where the notebook expects them. Edit this section to match your actual paths or add a download script.

## Use of AI tools

I used Claude (Anthropic) throughout the project to help plan the experimental design, choose datasets, explain concepts such as data leakage and group-aware cross-validation, review and debug my code, and revise report drafts. I wrote the notebook code step by step, checked every number in the report against my notebook outputs, and edited the text to reflect my own understanding.

## References

- R. Caruana and A. Niculescu-Mizil. An empirical comparison of supervised learning algorithms. ICML, 2006.
- Centers for Disease Control and Prevention. CDC Diabetes Health Indicators. UCI Machine Learning Repository, 2023.
- Najmusseher and P. K. Nizar Banu. BEED: Bangalore EEG Epilepsy Dataset. UCI Machine Learning Repository, 2024.
- B. Erdogdu Sakar et al. Collection and analysis of a Parkinson speech dataset with multiple types of sound recordings. IEEE JBHI, 17(4):828-834, 2013.
- O. Roesler. EEG Eye State. UCI Machine Learning Repository, 2013.
- F. Pedregosa et al. Scikit-learn: Machine learning in Python. JMLR, 12:2825-2830, 2011.

## Contact

Brandon Nieto, UC San Diego, Cognitive Science (Machine Learning and Neural Computation)
