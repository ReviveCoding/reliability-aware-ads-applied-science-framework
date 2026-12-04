import numpy as np
import pandas as pd

from scripts import run_esci_relevance_local as esci


def test_query_metrics_share_score_order_and_preserve_ties():
    groups = []
    expected = []
    for n in (2, 3, 9, 12):
        scores = np.arange(n) % 3
        labels = np.zeros(n) if n == 3 else np.arange(n) % 4
        frame = pd.DataFrame(dict(query_id=n, score=scores, label_num=labels))
        groups.append(frame)
        if n < 3:
            continue
        ranked = labels[np.argsort(scores)[::-1][:10]]
        ideal = esci.dcg(np.sort(labels)[::-1][:10])
        expected.append(dict(
            query_id=str(n), n=n, ndcg_at_10=esci.dcg(ranked) / ideal if ideal else 0.0,
            recall_at_10=(ranked > 0).sum() / (labels > 0).sum() if labels.any() else 0.0,
            precision_at_10=(ranked > 0).mean(),
            high_rank_irrelevant_rate=frame.sort_values("score", ascending=False).head(10).label_num.eq(0).mean(),
        ))
    import unittest.mock as mock
    original = esci._ranked_labels
    with mock.patch.object(esci, "_ranked_labels", wraps=original) as rank:
        pd.testing.assert_frame_equal(esci.evaluate_by_query(pd.concat(groups), "score"),
                                      pd.DataFrame(expected))
        assert rank.call_count == 3
