# AIGCT support

Python tools for AIGCT cohort analysis and OpenRouter-assisted variant evaluation.

## Requirements

- Python 3.10 or newer
- An OpenRouter API key for LLM scoring

## Clone and install

```bash

git clone <repository-url>
cd aigct-support
python3 -m venv .venv_aigcts
source .venv_aigcts/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

On Windows PowerShell, activate the environment with:

```powershell
.venv_aigcts\Scripts\Activate.ps1
```

## LLM variant scoring

Set the API key in the shell; do not commit it:

```bash
export OPENROUTER_API_KEY="your-key"
```

The input CSV must contain:

- `GENOME_ASSEMBLY`
- `CHROMOSOME`
- `POSITION`
- `REFERENCE_NUCLEOTIDE`
- `ALTERNATE_NUCLEOTIDE`

The variant metadata CSV is merged by these genomic coordinates:

```bash
python llm_vep/submit_variants.py \
  variants.csv \
  variant_metadata.csv \
  scored_variants.csv \
  --disease-area CANCER \
  --model openai/gpt-4o-mini \
  --api-mode sync \
  --score-source OPENROUTER
```

The main options are:

- `--disease-area`: disease context, such as `CANCER` or `GENERAL`
- `--model`: OpenRouter model name
- `--temperature`: sampling temperature
- `--api-mode`: `sync` or `batch`
- `--batch-size`: variants per prompt chunk
- `--chunks-per-openrouter-batch`: prompt chunks per batch API call
- `--skip-rows`: leading data rows to skip
- `--variant-source`: source description included in the prompt
- `--score-source`: value written to the `SCORE_SOURCE` column
- `--exclude-name`: CSV of variants to exclude
- `--output-mode`: `overwrite` or `append`
- `--api-key`: API key override; prefer `OPENROUTER_API_KEY`

Output is written to the path supplied as `output_name`. It includes the variant coordinates and score columns (`RAW_SCORE` and `RANK_SCORE`, plus metadata columns when available).

See [LLM VEP usage](llm_vep/README.md).

## Compare repeated runs

All files must contain the same required genomic-coordinate columns and a common score column:

```bash
python llm_vep/compare_runs.py \
  run1.csv run2.csv run3.csv \
  --score-column RAW_SCORE \
  --tolerance 0.05 \
  --output comparison_summary.csv \
  --output-averaged averaged_scores.csv
```

The comparison matches variants by genomic coordinates and reports, for each pair of runs:

- shared variant count
- number of `-1.0` missing/error scores
- mean, median, and maximum absolute score delta
- Pearson correlation (`pearson_r`)
- Spearman rank correlation (`spearman_rho`), with average ranks for ties
- fraction within the requested tolerance
- distinct score value counts

Run `python llm_vep/compare_runs.py --help` for all options.

## Other commands

```bash
python llm_vep/submit_variants.py --help
python llm_vep/compare_runs.py --help
```

## Test and lint

```bash
./scripts/check_hygiene.sh
pytest -q
ruff check .
ruff format --check .
```

## Repository conventions

- Raw data, cluster output, credentials, virtual environments, and scratch files must not be committed.
- Machine-local paths should be parameterized or supplied through environment variables.
