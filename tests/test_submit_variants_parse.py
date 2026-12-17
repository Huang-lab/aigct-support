"""Regression tests for strict score parsing, metadata/NaN hygiene, CSV writing, and batch API parsing."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "llm_vep" / "submit_variants.py"
SPEC = importlib.util.spec_from_file_location("submit_variants", MODULE_PATH)
submit_variants = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(submit_variants)

parse = submit_variants.parse_score_and_rationale
NO_SCORE = submit_variants.NO_SCORE
DUMMY_TOKEN = "-".join(("fixture", "placeholder"))


def test_no_score_marker_is_minus_one():
    assert NO_SCORE == -1.0


@pytest.mark.parametrize(
    ("reply", "expected_score"),
    [
        ('{"score": 0.82, "rationale": "x"}', 0.82),
        ('{"SCORE": 0.45, "RATIONALE": "case-insensitive key"}', 0.45),
        ('```json\n{"score": 0.4, "rationale": "x"}\n```', 0.4),
        ('{"score": "0.7", "rationale": "x"}', 0.7),
        ('{"score": 0, "rationale": "benign"}', 0.0),
        ('{"score": 1.0}', 1.0),
        ('Result: {"score": 0.7, "rationale": "x"} as asked.', 0.7),
        ('{"score": 0.65, "rationale": "Disrupts motif {A in promoter"}', 0.65),
        ('{"score": 0.35, "rationale": "Bracket [1 in string"}', 0.35),
        # Malformed outer JSON where raw_decode fails but explicit pair precedes }, ], or ,
        ('Note: {"score": 0.6 , broken_tail}', 0.6),
        ('Note: {broken_key, "score": 0.6}', 0.6),
        ('Note: {broken_key, "score": 0.6 }', 0.6),
        ('Note: [{broken_key, "score": 0.6]', 0.6),
        ("0.73", 0.73),
        ("0", 0.0),
        ("1", 1.0),
    ],
)
def test_explicit_valid_scores_are_parsed(reply: str, expected_score: float):
    assert parse(reply)[0] == pytest.approx(expected_score)


def test_non_ascii_prose_rationale_is_not_mojibaked():
    score, rationale = parse("Variante probablement pathogène, environ 0.9.")
    assert score == NO_SCORE
    assert "pathogène" in rationale


@pytest.mark.parametrize(
    "reply",
    [
        "On a scale from 0 to 1 I would rate this variant 0.85.",
        "I cannot assess variant 1 from coordinates alone, so I have no score to give.",
        "We need to evaluate this. The base rate for 1 in 20 is low, so the final answer is 0.2",
        "0.85 is my rough estimate, though evidence is uncertain.",
        "1 in 20 variants like this is pathogenic.",
        "I'm sorry, but I can't assess this variant.",
        "I would put it at about 0.7.",
        '{"score": null, "rationale": "I do not know this variant."}',
        '{"rationale": "No score key returned."}',
        'Note: {"score": null, broken_tail}',
        "null",
        "",
        "   ",
    ],
)
def test_prose_refusals_and_null_do_not_invent_scores(reply: str):
    assert parse(reply)[0] == NO_SCORE


@pytest.mark.parametrize(
    "reply",
    [
        '{"score": 0.',
        '{"score": 0.8',
        '{"score": 0.87, "rationale": "This is a strong candidate"',
        'Result: {"score": 0.',
        'Result: {"score": 0.8',
        '[{"row_id": 0, "score": 0.4}',
    ],
)
def test_truncated_json_score_payloads_raise(reply: str):
    with pytest.raises(ValueError, match=r"truncated|token limit"):
        parse(reply)


@pytest.mark.parametrize(
    "reply",
    [
        '{"score": true}',
        '{"score": false}',
        '{"score": 7}',
        '{"score": -0.25}',
        '{"score": 1.01}',
        '{"score": "nan"}',
        '{"score": NaN}',
        '{"score": Infinity}',
        '{"score": "high"}',
        '{"score": ""}',
        '{"score": [0.5]}',
        'Note: {"score": true, broken_tail}',
        'Note: {"score": 7, broken_tail}',
        "true",
        "85",
        "-0.2",
        "1.5",
        "NaN",
        "inf",
    ],
)
def test_out_of_range_boolean_and_nan_scores_raise(reply: str):
    with pytest.raises(ValueError):
        parse(reply)


def test_batch_results_validate_range_boolean_nan_and_missing_score():
    assert submit_variants.parse_batch_results(
        '[{"row_id": 0, "score": 0.4, "rationale": "x"}, {"row_id": 1, "score": 0.0}]'
    ) == {0: (0.4, "x"), 1: (0.0, "")}
    assert submit_variants.parse_batch_results("[0.0, 1.0]") == {
        0: (0.0, ""),
        1: (1.0, ""),
    }
    for bad in (
        '[{"row_id": 0, "score": 7}]',
        '[{"row_id": 0, "score": -0.1}]',
        '[{"row_id": 0, "score": true}]',
        '[{"row_id": 0, "score": NaN}]',
        '[{"row_id": 0, "score": "nan"}]',
        '[{"row_id": 0, "rationale": "missing score"}]',
        '[{"row_id": 0, "score": null}]',
        "[0.2, 3]",
        "[0.2, -0.5]",
        "[true]",
    ):
        with pytest.raises(ValueError):
            submit_variants.parse_batch_results(bad)


def test_metadata_merge_cleans_nan_fields_and_gene_aa_false_positive(tmp_path: Path):
    inp = tmp_path / "labels.csv"
    var = tmp_path / "variant.csv"
    inp.write_text(
        "genome_assembly,chromosome,position,reference_nucleotide,alternate_nucleotide\n"
        "hg38,7,140753336,A,T\n"
        "hg38,17,80104542,G,A\n",
        encoding="utf-8",
    )
    var.write_text(
        "GENOME_ASSEMBLY,CHROMOSOME,POSITION,REFERENCE_NUCLEOTIDE,ALTERNATE_NUCLEOTIDE,"
        "GENE_SYMBOL,ENSEMBL_TRANSCRIPT_ID,REFERENCE_AMINO_ACID,ALTERNATE_AMINO_ACID,"
        "AMINO_ACID_POSITION,RS_DBSNP\n"
        "hg38,7,140753336,A,T,BRAF,ENST00000646891,V,E,600,rs113488022\n"
        "hg38,17,80104542,G,A,GAA,,,,,\n",
        encoding="utf-8",
    )

    _fields, rows = submit_variants.read_variant_rows(str(inp), str(var))
    assert len(rows) == 2

    p0 = submit_variants.build_prompt("CANCER", rows[0])
    assert "- GENE SYMBOL: BRAF" in p0
    assert "- AMINO ACID POSITION: 600\n" in p0
    assert "600.0" not in p0
    assert "The provided annotations indicate a coding-region consequence" in p0

    p1 = submit_variants.build_prompt("CANCER", rows[1])
    assert "nan" not in p1.lower()
    # Gene symbol 'GAA' contains 'aa', which must NOT trigger an explicit coding annotation claim
    assert "The provided annotations indicate a coding-region consequence" not in p1
    assert "Assume these variants are coding-region submissions" in p1

    # Gene symbol 'UTRN' (Utrophin) contains 'utr', which must NOT trigger a non-coding UTR instruction
    p_utrn = submit_variants.build_prompt(
        "GENERAL",
        {
            "GENOME_ASSEMBLY": "hg38",
            "CHROMOSOME": "6",
            "POSITION": 144285000,
            "REFERENCE_NUCLEOTIDE": "G",
            "ALTERNATE_NUCLEOTIDE": "A",
            "GENE_SYMBOL": "UTRN",
            "REFERENCE_AMINO_ACID": "R",
            "ALTERNATE_AMINO_ACID": "Q",
            "AMINO_ACID_POSITION": 120,
        },
    )
    assert "The provided annotations indicate a coding-region consequence" in p_utrn
    assert "explicit non-coding annotation" not in p_utrn

    bp = submit_variants.build_batch_prompt("CANCER", rows)
    assert "GENE SYMBOL: BRAF" in bp
    assert "AMINO ACID POSITION: 600" in bp
    assert "600.0" not in bp
    assert "nan" not in bp.lower()


def test_nan_rs_dbsnp_does_not_write_literal_nan_column(tmp_path: Path, monkeypatch):
    inp = tmp_path / "inp.csv"
    var = tmp_path / "var.csv"
    out = tmp_path / "out.csv"
    inp.write_text(
        "GENOME_ASSEMBLY,CHROMOSOME,POSITION,REFERENCE_NUCLEOTIDE,ALTERNATE_NUCLEOTIDE\n"
        "hg38,17,100,A,G\n",
        encoding="utf-8",
    )
    var.write_text(
        "GENOME_ASSEMBLY,CHROMOSOME,POSITION,REFERENCE_NUCLEOTIDE,ALTERNATE_NUCLEOTIDE,RS_DBSNP\n"
        "hg38,17,100,A,G,\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(submit_variants, "call_openrouter", lambda *a, **kw: (0.25, ""))
    submit_variants.write_output_csv(str(inp), str(var), out, api_key=DUMMY_TOKEN, api_mode="sync")
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 1
    assert "RS_DBSNP" not in rows[0]
    assert "nan" not in out.read_text(encoding="utf-8").lower()


def test_score_variants_allows_none_output_path_and_keeps_consistent_csv_schema(
    tmp_path: Path, monkeypatch
):
    sample_rows = [
        {
            "GENOME_ASSEMBLY": "hg38",
            "CHROMOSOME": "17",
            "POSITION": 100 + i,
            "REFERENCE_NUCLEOTIDE": "A",
            "ALTERNATE_NUCLEOTIDE": "G",
            "RS_DBSNP": "" if i < 2 else "rs999",
        }
        for i in range(4)
    ]
    replies = iter([(0.1, ""), (0.2, ""), (0.3, "late rationale"), (0.4, "")])
    monkeypatch.setattr(submit_variants, "call_openrouter", lambda *a, **kw: next(replies))

    # output_path=None must not raise AttributeError
    scores, _rats = submit_variants.score_variants(
        sample_rows[:1], "CANCER", DUMMY_TOKEN, "m", 0.1, 1, output_path=None
    )
    assert scores == [pytest.approx(0.1)]

    # Multi-chunk flush where RS_DBSNP/rationale appear only in chunk 2 must keep uniform column counts
    replies2 = iter([(0.1, ""), (0.2, ""), (0.3, "late rationale"), (0.4, "")])
    monkeypatch.setattr(submit_variants, "call_openrouter", lambda *a, **kw: next(replies2))
    out = tmp_path / "chunked.csv"
    submit_variants.score_variants(
        sample_rows,
        "CANCER",
        DUMMY_TOKEN,
        "m",
        0.1,
        1,
        progress_interval=2,
        output_path=out,
    )
    lines = out.read_text(encoding="utf-8").splitlines()
    widths = {len(next(csv.reader([ln]))) for ln in lines}
    assert widths == {10}
    parsed_rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert parsed_rows[2]["RS_DBSNP"] == "rs999"

    # Also verify append resume can read the resulting CSV via pd.read_csv without ParserError
    inp = tmp_path / "inp4.csv"
    with inp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(submit_variants.REQUIRED_COLUMNS)
        for r in sample_rows:
            w.writerow([r[c] for c in submit_variants.REQUIRED_COLUMNS])
    _, remaining = submit_variants.read_variant_rows(
        str(inp), output_path=out, output_mode="append"
    )
    assert remaining == []


def test_missing_output_parent_fails_before_api_calls_and_empty_overwrite_replaces_stale_file(
    tmp_path: Path, monkeypatch
):
    inp = tmp_path / "inp.csv"
    inp.write_text(
        "GENOME_ASSEMBLY,CHROMOSOME,POSITION,REFERENCE_NUCLEOTIDE,ALTERNATE_NUCLEOTIDE\n"
        "hg38,17,100,A,G\n",
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(
        submit_variants,
        "call_openrouter",
        lambda *a, **kw: calls.append(1) or (0.5, ""),
    )

    missing_out = tmp_path / "no_such_dir" / "out.csv"
    with pytest.raises(FileNotFoundError, match="Output directory"):
        submit_variants.write_output_csv(str(inp), output_path=missing_out, api_key=DUMMY_TOKEN)
    assert calls == []

    # Empty post-merge overwrite must overwrite stale content instead of leaving old rows
    var = tmp_path / "var_other.csv"
    var.write_text(
        "GENOME_ASSEMBLY,CHROMOSOME,POSITION,REFERENCE_NUCLEOTIDE,ALTERNATE_NUCLEOTIDE\n"
        "hg38,17,999,A,G\n",
        encoding="utf-8",
    )
    stale = tmp_path / "stale.csv"
    stale.write_text("STALE_HEADER\n1\n", encoding="utf-8")
    submit_variants.write_output_csv(
        str(inp),
        str(var),
        stale,
        api_key=DUMMY_TOKEN,
        output_mode="overwrite",
    )
    assert stale.exists()
    assert not stale.read_text(encoding="utf-8").startswith("STALE_HEADER")
    assert list(csv.DictReader(stale.open(encoding="utf-8"))) == []


def test_documented_batch_shape_finalizing_status_and_append_deduplication(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(submit_variants.time, "sleep", lambda _s: None)
    inp = tmp_path / "batch_inp.csv"
    with inp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(submit_variants.REQUIRED_COLUMNS)
        for pos in (10, 20, 30, 40):
            w.writerow(["hg38", "17", pos, "A", "G"])

    post_calls = []
    poll_counts: dict[str, int] = {}

    def fake_post(_key, _ep, payload, _timeout=60):
        bid = f"batch_{len(post_calls) + 1}"
        post_calls.append((bid, payload))
        poll_counts[bid] = 0
        return {"id": bid, "status": "validating"}

    def fake_get(_key, ep, _timeout=60):
        bid = ep.rsplit("/", 1)[-1]
        poll_counts[bid] += 1
        if poll_counts[bid] == 1:
            return {"id": bid, "status": "finalizing"}
        _, payload = next(item for item in post_calls if item[0] == bid)
        results = []
        for req in payload["requests"]:
            n_rows = req["body"]["messages"][0]["content"].count("row_id:")
            content = (
                "["
                + ", ".join(
                    f'{{"row_id": {i}, "score": {0.2 + 0.1 * i:.4f}, "rationale": "ok"}}'
                    for i in range(n_rows)
                )
                + "]"
            )
            results.append(
                {
                    "id": "res_" + req["custom_id"],
                    "custom_id": req["custom_id"],
                    "response": {
                        "status_code": 200,
                        "request_id": "req_1",
                        "body": {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": content},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                    },
                    "error": None,
                }
            )
        return {"id": bid, "status": "completed", "results": results}

    monkeypatch.setattr(submit_variants, "_post_openrouter_json", fake_post)
    monkeypatch.setattr(submit_variants, "_get_openrouter_json", fake_get)
    monkeypatch.setattr(
        submit_variants,
        "call_openrouter",
        lambda *a, **kw: pytest.fail("sync call_openrouter should not be used"),
    )

    out = tmp_path / "batch_out.csv"
    submit_variants.write_output_csv(
        str(inp),
        output_path=out,
        api_key=DUMMY_TOKEN,
        api_mode="batch",
        batch_size=2,
        chunks_per_openrouter_batch=1,
        progress_interval=2,
        output_mode="append",
    )
    written = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(post_calls) == 2
    assert len(written) == 4
    assert [r["POSITION"] for r in written] == ["10", "20", "30", "40"]

    # Also verify api_mode='batch' with default sizes (1, 1) uses the batch endpoint
    out_single_batch = tmp_path / "single_batch.csv"
    inp1 = tmp_path / "inp1.csv"
    inp1.write_text(
        "GENOME_ASSEMBLY,CHROMOSOME,POSITION,REFERENCE_NUCLEOTIDE,ALTERNATE_NUCLEOTIDE\n"
        "hg38,17,55,A,G\n",
        encoding="utf-8",
    )
    before = len(post_calls)
    submit_variants.write_output_csv(
        str(inp1),
        output_path=out_single_batch,
        api_key=DUMMY_TOKEN,
        api_mode="batch",
    )
    assert len(post_calls) == before + 1

    # Verify batch item errors and HTTP >= 400 and length truncations are rejected
    with pytest.raises(RuntimeError, match="error"):
        submit_variants._extract_batch_response_text(
            {"custom_id": "variants-0", "error": {"message": "provider failed"}}
        )
    with pytest.raises(RuntimeError, match="HTTP 502"):
        submit_variants._extract_batch_response_text(
            {
                "custom_id": "variants-0",
                "response": {"status_code": 502, "body": {"error": "bad gateway"}},
                "error": None,
            }
        )
    with pytest.raises(ValueError, match="truncated"):
        submit_variants._extract_batch_response_text(
            {
                "custom_id": "variants-0",
                "response": {
                    "status_code": 200,
                    "body": {
                        "choices": [
                            {
                                "message": {"content": '[{"row_id": 0, "score": 0.1}'},
                                "finish_reason": "length",
                            }
                        ]
                    },
                },
                "error": None,
            }
        )
