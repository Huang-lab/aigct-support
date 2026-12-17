"""Regression tests for llm_vep.compare_runs metrics, NO_SCORE handling, and multi-run averaging."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest
from llm_vep.compare_runs import (
    average_ranks,
    compare_runs,
    main,
    pairwise_metrics,
    pearson_correlation,
    read_run_csv,
    spearman_correlation,
)


def _write_run(
    path: Path,
    rows: list[tuple[int, str]],
    score_col: str = "RAW_SCORE",
) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "GENOME_ASSEMBLY",
                "CHROMOSOME",
                "POSITION",
                "REFERENCE_NUCLEOTIDE",
                "ALTERNATE_NUCLEOTIDE",
                score_col,
            ]
        )
        for pos, val in rows:
            w.writerow(["hg38", "17", pos, "A", "G", val])


def test_average_ranks_assign_average_rank_to_ties():
    assert average_ranks([1.0, 2.0, 2.0, 4.0]) == [1.0, 2.5, 2.5, 4.0]


def test_spearman_correlation_is_perfect_inverse():
    assert spearman_correlation([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == -1.0


def test_spearman_correlation_handles_ties():
    result = spearman_correlation([1.0, 2.0, 2.0, 4.0], [1.0, 4.0, 3.0, 2.0])
    assert result == pytest.approx(1.0 / math.sqrt(10.0))


def test_pairwise_metrics_includes_spearman_and_variant_counts():
    metrics, _ = pairwise_metrics(
        {"a": 0.0, "b": 0.25, "c": 0.50, "d": 0.9},
        {"a": 1.0, "b": 0.50, "c": 0.25, "e": 0.5},
        0.25,
    )
    assert metrics["spearman_rho"] == -1.0
    assert "spearman_r" not in metrics
    assert metrics["run_a_variants"] == 4
    assert metrics["run_b_variants"] == 4
    assert metrics["union_variants"] == 5
    assert metrics["shared_variants"] == 3
    assert metrics["valid_shared_variants"] == 3
    # Deltas are [1.0, 0.25, 0.25] -> exactly 2/3 within <= 0.25 tolerance (exact binary float)
    assert metrics["frac_within_tolerance"] == pytest.approx(2.0 / 3.0)


def test_pairwise_metrics_even_median_and_zero_variance_nan():
    metrics, _ = pairwise_metrics(
        {"v1": 0.1, "v2": 0.2, "v3": 0.3, "v4": 0.4},
        {"v1": 0.1, "v2": 0.3, "v3": 0.6, "v4": 0.9},
        0.05,
    )
    # Deltas sorted: [0.0, 0.1, 0.3, 0.5] -> even-length median = (0.1 + 0.3) / 2 = 0.2
    assert metrics["median_abs_delta"] == pytest.approx(0.2)
    assert math.isnan(pearson_correlation([0.5, 0.5], [0.1, 0.9]))


def test_pairwise_metrics_excludes_minus_one_no_score_markers():
    scores_a = {f"v{i}": 0.1 * i for i in range(1, 9)}
    scores_b = dict(scores_a)
    scores_a["v9"] = 0.85
    scores_b["v9"] = -1.0
    scores_a["v10"] = 1.00
    scores_b["v10"] = -1.0

    metrics, pair_avg = pairwise_metrics(scores_a, scores_b, 0.05)
    assert metrics["shared_variants"] == 10
    assert metrics["num_minus_one_variants"] == 2
    assert metrics["valid_shared_variants"] == 8
    assert metrics["mean_abs_delta"] == pytest.approx(0.0)
    assert metrics["pearson_r"] == pytest.approx(1.0)
    assert metrics["spearman_rho"] == pytest.approx(1.0)
    assert metrics["frac_within_tolerance"] == pytest.approx(1.0)
    assert len(pair_avg) == 8
    assert all(row["variant_id"] not in {"v9", "v10"} for row in pair_avg)


def test_read_run_csv_rejects_duplicate_variants_and_non_finite_scores(tmp_path: Path):
    dup = tmp_path / "dup.csv"
    _write_run(dup, [(100, "0.2"), (100, "0.8")])
    with pytest.raises(ValueError, match="Duplicate variant"):
        read_run_csv(str(dup))

    nan_csv = tmp_path / "nan.csv"
    _write_run(nan_csv, [(100, "nan")])
    with pytest.raises(ValueError, match="Non-finite score"):
        read_run_csv(str(nan_csv))


def test_three_run_compare_deduplicates_averages_excludes_minus_one_and_writes_aigct_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    r3 = tmp_path / "r3.csv"
    _write_run(
        r1,
        [(100, "0.20"), (200, "1.00"), (300, "-1.0")],
        score_col="CUSTOM_SCORE",
    )
    _write_run(
        r2,
        [(100, "0.40"), (200, "-1.0"), (300, "-1.0")],
        score_col="CUSTOM_SCORE",
    )
    _write_run(
        r3,
        [(100, "0.60"), (200, "0.80"), (300, "-1.0")],
        score_col="CUSTOM_SCORE",
    )

    summaries, averaged = compare_runs(
        [str(r1), str(r2), str(r3)], score_column="CUSTOM_SCORE", tolerance=0.05
    )
    assert len(summaries) == 3
    assert len(averaged) == 2
    by_id = {str(item["variant_id"]): float(item["score"]) for item in averaged}
    assert by_id["hg38:17:100:A:G"] == pytest.approx(0.40)
    assert by_id["hg38:17:200:A:G"] == pytest.approx(0.90)

    out_sum = tmp_path / "summary.csv"
    out_avg = tmp_path / "avg.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_runs.py",
            str(r1),
            str(r2),
            str(r3),
            "--score-column",
            "CUSTOM_SCORE",
            "--output",
            str(out_sum),
            "--output-averaged",
            str(out_avg),
        ],
    )
    assert main() == 0
    written = list(csv.DictReader(out_avg.open(encoding="utf-8")))
    assert len(written) == 2
    assert set(written[0].keys()) >= {
        "GENOME_ASSEMBLY",
        "CHROMOSOME",
        "POSITION",
        "REFERENCE_NUCLEOTIDE",
        "ALTERNATE_NUCLEOTIDE",
        "SCORE_SOURCE",
        "RAW_SCORE",
        "RANK_SCORE",
        "CUSTOM_SCORE",
    }
    assert written[0]["SCORE_SOURCE"] == "AVERAGED"
    assert float(written[0]["RAW_SCORE"]) == pytest.approx(0.40)
    assert float(written[0]["RANK_SCORE"]) == pytest.approx(0.40)
    assert float(written[0]["CUSTOM_SCORE"]) == pytest.approx(0.40)

    # Round-trip back through read_run_csv must succeed with zero duplicate-variant error
    reloaded = read_run_csv(str(out_avg), score_column="CUSTOM_SCORE")
    assert len(reloaded) == 2
