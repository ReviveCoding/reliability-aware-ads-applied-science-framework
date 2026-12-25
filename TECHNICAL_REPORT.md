# Which advertising decisions improve on public benchmarks?

Technical report · reliability-aware-ads-applied-science-framework

The experiments separate click prediction, relevance ranking, incremental response and policy evaluation. The same model can order clicks well and still lack evidence for changing who receives an intervention. Each comparison below uses a reference from its own data split.

## Click prediction and search relevance

| Evaluation | Reference | Candidate | Change |
| --- | ---: | ---: | ---: |
| Criteo click ROC-AUC | 0.7205 | 0.7216 | +0.0011 |
| Criteo click log loss | 0.12940 | 0.12917 | −0.00023 |
| Criteo click ECE | 0.00351 | 0.00212 | −0.00139 |
| ESCI v2 NDCG@10 | 0.6498 | 0.6761 | +0.0263 |
| ESCI v2 recall@10 | 0.5727 | 0.5742 | +0.0015 |

The validation-selected logistic plus DeepFM ensemble reduced calibration error by 39.6% versus logistic regression. Residual logit correction reached 0.00229 and did not displace DeepFM. In ESCI v2, expansion plus expected gain increased top-ten quality while high-rank irrelevant exposure fell from 0.1529 to 0.1498. The earlier TF-IDF study uses a different comparison.

## Targeting and logged-policy support

At 20% capacity on the Criteo Uplift sample, the T-learner achieved uplift 0.003468 versus 0.006609 for the conversion-probability baseline. The uplift model failed to improve that allocation.

For Open Bandit, use the corrected five-fold cross-fitted analysis in the audit below. The doubly robust estimate of marginal reward per observed position was 0.002755149 versus a logged mean of 0.0042. Effective sample size was about 343 out of 10,000. The exploratory interval [0.000820700, 0.004794984] treats rows as independent and fixes fitted nuisance scores. It is neither a paired lift interval nor a full-slate estimate.

## Verification

Reconcile the ranking and click rows with their module reports. For policy evaluation, the corrected audit supersedes the older summary. Its synthetic known-value check tests estimator behavior only. The logged comparison does not support a policy change.

## Source record

- [Project documentation at 1ddd4b856](https://github.com/ReviveCoding/reliability-aware-ads-applied-science-framework/blob/1ddd4b856a5b0d1e8827a156798edc4e17381d4c/README.md)
- [reports/criteo_click_deepctr_gpu_v2_report.md](https://github.com/ReviveCoding/reliability-aware-ads-applied-science-framework/blob/1ddd4b856a5b0d1e8827a156798edc4e17381d4c/reports/criteo_click_deepctr_gpu_v2_report.md)
- [reports/esci_abc_reranker_v2_report.md](https://github.com/ReviveCoding/reliability-aware-ads-applied-science-framework/blob/1ddd4b856a5b0d1e8827a156798edc4e17381d4c/reports/esci_abc_reranker_v2_report.md)
- [reports/criteo_uplift_public_report.md](https://github.com/ReviveCoding/reliability-aware-ads-applied-science-framework/blob/1ddd4b856a5b0d1e8827a156798edc4e17381d4c/reports/criteo_uplift_public_report.md)
- [reports/ope_correction_audit.md](https://github.com/ReviveCoding/reliability-aware-ads-applied-science-framework/blob/1ddd4b856a5b0d1e8827a156798edc4e17381d4c/reports/ope_correction_audit.md)
