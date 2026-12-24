# Calibration Report

## Raw vs Empirical-Bayes

| variant         |   roc_auc |    pr_auc |   log_loss |     brier |       ece |
|:----------------|----------:|----------:|-----------:|----------:|----------:|
| raw             |  0.405388 | 0.0567663 |   0.69342  | 0.0724164 | 0.08155   |
| empirical_bayes |  0.502506 | 0.0633281 |   0.236543 | 0.0580142 | 0.0449888 |

## Worst Slice Summary

| worst_slice   |   worst_ece |   worst_slice_n |
|:--------------|------------:|----------------:|
| category=home |    0.107047 |              23 |
