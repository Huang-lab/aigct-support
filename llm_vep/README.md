# LLM VEP scoring

The `llm_vep` tools submit single-nucleotide variants to OpenRouter and compare repeated scoring runs.

## Required input columns

Both scoring input and comparison CSV files must contain:

- `GENOME_ASSEMBLY`
- `CHROMOSOME`
- `POSITION`
- `REFERENCE_NUCLEOTIDE`
- `ALTERNATE_NUCLEOTIDE`

## Installation

```bash
cd aigct-support
python3 -m venv .venv_aigcts
source .venv_aigcts/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Set an API key only in the local shell or environment:

```bash
export OPENROUTER_API_KEY="your-key"
```

## Submit variants

```bash
python llm_vep/submit_variants.py \
  variants.csv \
  variant_metadata.csv \
  scored_variants.csv \
  --disease-area CANCER \
  --model openai/gpt-4o-mini \
  --temperature 0.1 \
  --api-mode sync \
  --batch-size 1 \
  --score-source OPENROUTER \
  --output-mode overwrite
```

The first positional argument is the variants to score. The second positional argument is the metadata CSV to merge by genomic coordinates. The third positional argument is the output path.

Important options:

- `--disease-area`: disease context, such as `GENERAL` or `CANCER`
- `--model`: OpenRouter model name
- `--temperature`: model sampling temperature
- `--api-mode`: `sync` or `batch`
- `--batch-size`: variants per prompt chunk
- `--chunks-per-openrouter-batch`: prompt chunks per batch API call
- `--skip-rows`: leading data rows to skip
- `--variant-source`: source description included in prompts
- `--score-source`: source label in `SCORE_SOURCE`
- `--exclude-name`: CSV containing variants to exclude
- `--output-mode`: `overwrite` or `append`

The output contains genomic coordinates and normalized scores in `RAW_SCORE` and `RANK_SCORE`. Available metadata such as `RS_DBSNP` and `RATIONALE` is included when present.

All variants are treated as single-point substitutions, and all valid scores should be normalized to the range `[0, 1]`.

## Compare repeated runs

```bash
python llm_vep/compare_runs.py \
  run1.csv run2.csv run3.csv \
  --score-column RAW_SCORE \
  --tolerance 0.05 \
  --output comparison_summary.csv \
  --output-averaged averaged_scores.csv
```

Variants are matched by genomic coordinates. For every pair of runs, the summary reports:

- shared variant count
- count of `-1.0` scores
- mean, median, and maximum absolute delta
- Pearson correlation in `pearson_r`
- Spearman rank correlation in `spearman_rho`, including average ranks for ties
- fraction within the `--tolerance` threshold
- distinct score value counts

The `--output-averaged` file writes the per-variant mean of every pair's scores.

Run either script with `--help` for the complete option list.
