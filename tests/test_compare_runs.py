import math

from llm_vep.compare_runs import average_ranks, pairwise_metrics, spearman_correlation


def test_average_ranks_assign_average_rank_to_ties():
    assert average_ranks([1.0, 2.0, 2.0, 4.0]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman_correlation_is_perfect_inverse():
    assert spearman_correlation([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == -1.0


def test_spearman_correlation_handles_ties():
    result = spearman_correlation([1.0, 2.0, 2.0, 4.0], [1.0, 4.0, 3.0, 2.0])
    assert math.isfinite(result)


def test_pairwise_metrics_includes_spearman():
    metrics, _ = pairwise_metrics({"a": 1.0, "b": 2.0}, {"a": 2.0, "b": 1.0}, 0.05)
    assert metrics["spearman_rho"] == -1.0
    assert metrics["spearman_r"] == -1.0
