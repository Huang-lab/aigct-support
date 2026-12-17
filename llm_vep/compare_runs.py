#!/usr/bin/env python3
"""Compare repeated LLM variant-scoring runs on the same variants."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

NO_SCORE = -1.0
DEFAULT_SCORE_COLUMN = "RAW_SCORE"
DEFAULT_VARIANT_COLUMNS = [
    "GENOME_ASSEMBLY",
    "CHROMOSOME",
    "POSITION",
    "REFERENCE_NUCLEOTIDE",
    "ALTERNATE_NUCLEOTIDE",
]


def canonical_name(name: str) -> str:
    return name.strip().upper().replace(" ", "_")


def normalize_fieldnames(fieldnames: Iterable[str]) -> dict[str, str]:
    return {canonical_name(field): field for field in fieldnames}


def read_run_csv(path: str, score_column: str = DEFAULT_SCORE_COLUMN) -> dict[str, float]:
    """Read a scoring CSV and return a mapping of variant_id -> score."""
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header row.")

        field_map = normalize_fieldnames(reader.fieldnames)
        missing = [col for col in DEFAULT_VARIANT_COLUMNS if canonical_name(col) not in field_map]
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")

        score_key = canonical_name(score_column)
        if score_key not in field_map:
            raise ValueError(
                f"{path} is missing the score column '{score_column}'. "
                f"Available columns: {', '.join(reader.fieldnames)}"
            )

        scores: dict[str, float] = {}
        for row in reader:
            variant_parts = [
                str(row.get(field_map.get(canonical_name(col), col), "")).strip()
                for col in DEFAULT_VARIANT_COLUMNS
            ]
            variant_id = ":".join(variant_parts)
            if variant_id in scores:
                raise ValueError(f"Duplicate variant {variant_id} in {path}.")
            raw_value = row.get(field_map[score_key], "")
            if raw_value in (None, ""):
                raise ValueError(f"Missing score for variant {variant_id} in {path}.")
            try:
                score = float(raw_value)
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric score '{raw_value}' for variant {variant_id} in {path}."
                ) from exc
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite score '{raw_value}' for variant {variant_id} in {path}."
                )
            scores[variant_id] = score

    return scores


def pearson_correlation(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")

    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)

    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))

    if den_x == 0.0 or den_y == 0.0:
        return float("nan")
    correlation = num / (den_x * den_y)
    if abs(correlation) >= 1.0 - 1e-12:
        return math.copysign(1.0, correlation)
    return max(-1.0, min(1.0, correlation))


def average_ranks(values: list[float]) -> list[float]:
    """Convert values to ranks (1-based), assigning average ranks to ties."""
    sorted_positions = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0

    while index < len(sorted_positions):
        end = index + 1
        value = values[sorted_positions[index]]
        while end < len(sorted_positions) and values[sorted_positions[end]] == value:
            end += 1

        average_rank = ((index + 1) + end) / 2.0
        for position in sorted_positions[index:end]:
            ranks[position] = average_rank
        index = end

    return ranks


def spearman_correlation(xs: list[float], ys: list[float]) -> float:
    """Calculate Spearman rank correlation, including average ranks for ties."""
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    return pearson_correlation(average_ranks(xs), average_ranks(ys))


def pairwise_metrics(
    scores_a: dict[str, float], scores_b: dict[str, float], tolerance: float
) -> tuple[dict[str, float | int | dict[float, int]], list[dict[str, float | str]]]:
    shared = sorted(set(scores_a) & set(scores_b))
    if not shared:
        raise ValueError("No shared variants between the two runs.")

    union_count = len(set(scores_a) | set(scores_b))
    minus_one_count = sum(1 for k in shared if scores_a[k] == NO_SCORE or scores_b[k] == NO_SCORE)
    valid_shared = [k for k in shared if scores_a[k] != NO_SCORE and scores_b[k] != NO_SCORE]
    vals_a = [scores_a[k] for k in valid_shared]
    vals_b = [scores_b[k] for k in valid_shared]

    averaged_scores: list[dict[str, float | str]] = [
        {"variant_id": k, "score": round((scores_a[k] + scores_b[k]) / 2.0, 6)}
        for k in valid_shared
    ]

    if valid_shared:
        deltas = [abs(a - b) for a, b in zip(vals_a, vals_b, strict=True)]
        sorted_deltas = sorted(deltas)
        mid = len(sorted_deltas) // 2
        median_delta = (
            sorted_deltas[mid]
            if len(sorted_deltas) % 2
            else (sorted_deltas[mid - 1] + sorted_deltas[mid]) / 2.0
        )
        mean_delta = sum(deltas) / len(deltas)
        max_delta = max(deltas)
        within = sum(1 for d in deltas if d <= tolerance) / len(deltas)
        pearson = pearson_correlation(vals_a, vals_b)
        spearman = spearman_correlation(vals_a, vals_b)
    else:
        mean_delta = float("nan")
        median_delta = float("nan")
        max_delta = float("nan")
        within = float("nan")
        pearson = float("nan")
        spearman = float("nan")

    shared_values = [scores_a[k] for k in shared] + [scores_b[k] for k in shared]
    value_counts = dict(sorted(Counter(shared_values).items()))

    return {
        "run_a_variants": len(scores_a),
        "run_b_variants": len(scores_b),
        "union_variants": union_count,
        "shared_variants": len(shared),
        "valid_shared_variants": len(valid_shared),
        "num_minus_one_variants": minus_one_count,
        "mean_abs_delta": mean_delta,
        "median_abs_delta": median_delta,
        "max_abs_delta": max_delta,
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "frac_within_tolerance": within,
        "value_counts": value_counts,
    }, averaged_scores


def average_across_runs(runs: list[dict[str, object]]) -> list[dict[str, float | str]]:
    """Compute one replicate-averaged score per unique variant across all runs, excluding NO_SCORE."""
    all_variant_ids = sorted(
        {vid for run in runs for vid in run["scores"]}  # type: ignore[attr-defined]
    )
    averaged: list[dict[str, float | str]] = []
    for vid in all_variant_ids:
        valid_values = [
            float(run["scores"][vid])  # type: ignore[index]
            for run in runs
            if vid in run["scores"] and run["scores"][vid] != NO_SCORE  # type: ignore[operator,index]
        ]
        if not valid_values:
            continue
        averaged.append(
            {
                "variant_id": vid,
                "score": round(sum(valid_values) / len(valid_values), 6),
            }
        )
    return averaged


def compare_runs(
    paths: list[str], score_column: str = DEFAULT_SCORE_COLUMN, tolerance: float = 0.05
) -> tuple[list[dict[str, object]], list[dict[str, float | str]]]:
    runs: list[dict[str, object]] = [
        {"name": Path(p).name, "path": p, "scores": read_run_csv(p, score_column)} for p in paths
    ]

    summaries: list[dict[str, object]] = []
    for left, right in combinations(runs, 2):
        metrics, _pairwise_averages = pairwise_metrics(
            left["scores"],  # type: ignore[arg-type]
            right["scores"],  # type: ignore[arg-type]
            tolerance,
        )
        summaries.append(
            {
                "run_a": left["name"],
                "run_b": right["name"],
                **metrics,
            }
        )

    averaged_scores = average_across_runs(runs)
    return summaries, averaged_scores


def write_summary_csv(path: str, rows: list[dict[str, object]]) -> None:
    output_path = Path(path)
    fieldnames = [
        "run_a",
        "run_b",
        "run_a_variants",
        "run_b_variants",
        "union_variants",
        "shared_variants",
        "valid_shared_variants",
        "num_minus_one_variants",
        "mean_abs_delta",
        "median_abs_delta",
        "max_abs_delta",
        "pearson_r",
        "spearman_rho",
        "frac_within_tolerance",
        "value_counts",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_averaged_csv(
    path: str,
    averaged_scores: list[dict[str, float | str]],
    score_column: str = DEFAULT_SCORE_COLUMN,
    score_source: str = "AVERAGED",
) -> None:
    averaged_output_path = Path(path)
    requested_col = canonical_name(score_column)
    fieldnames = [*DEFAULT_VARIANT_COLUMNS, "SCORE_SOURCE", "RAW_SCORE", "RANK_SCORE"]
    if requested_col not in fieldnames:
        fieldnames.append(requested_col)
    with averaged_output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in averaged_scores:
            components = str(row["variant_id"]).split(":", 4)
            output_row: dict[str, str] = {
                column: components[index] if index < len(components) else ""
                for index, column in enumerate(DEFAULT_VARIANT_COLUMNS)
            }
            formatted = f"{float(row['score']):.6f}"
            output_row["SCORE_SOURCE"] = score_source
            output_row["RAW_SCORE"] = formatted
            output_row["RANK_SCORE"] = formatted
            if requested_col not in {"RAW_SCORE", "RANK_SCORE"}:
                output_row[requested_col] = formatted
            writer.writerow(output_row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare repeated scoring runs from llm_vep submit_variants.py and summarize "
            "how different they are from each other."
        )
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Two or more CSV files produced by submit_variants.py to compare.",
    )
    parser.add_argument(
        "--score-column",
        default=DEFAULT_SCORE_COLUMN,
        help="Name of the score column in the CSV files (default: RAW_SCORE).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Delta threshold used to report the fraction of variants within tolerance.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV file to write the comparison summary to.",
    )
    parser.add_argument(
        "--output-averaged",
        default=None,
        help="Optional CSV file to write the averaged scores to.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if len(args.files) < 2:
        raise SystemExit("Provide at least two CSV files to compare.")

    rows, averaged_scores = compare_runs(
        args.files, score_column=args.score_column, tolerance=args.tolerance
    )

    print("Comparison summary")
    for row in rows:
        print(f"run_a: {row['run_a']} ({row['run_a_variants']} variants)")
        print(f"run_b: {row['run_b']} ({row['run_b_variants']} variants)")
        print(f"union_variants: {row['union_variants']}")
        print(f"shared_variants: {row['shared_variants']}")
        print(f"valid_shared_variants: {row['valid_shared_variants']}")
        print(f"num_minus_one_variants: {row['num_minus_one_variants']}")
        print(f"mean_abs_delta: {row['mean_abs_delta']:.6f}")
        print(f"median_abs_delta: {row['median_abs_delta']:.6f}")
        print(f"max_abs_delta: {row['max_abs_delta']:.6f}")
        print(f"pearson_r: {row['pearson_r']:.6f}")
        print(f"spearman_rho: {row['spearman_rho']:.6f}")
        print(f"frac_within_tolerance: {row['frac_within_tolerance']:.6f}")
        print(f"value_counts: {row['value_counts']}")
        print()

    if args.output:
        write_summary_csv(args.output, rows)
        print(f"Wrote comparison summary to {args.output}")
    if args.output_averaged:
        write_averaged_csv(args.output_averaged, averaged_scores, score_column=args.score_column)
        print(f"Wrote averaged scores to {args.output_averaged}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
