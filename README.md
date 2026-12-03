# AIGCT support

Python tools for AIGCT analysis and OpenRouter-assisted variant evaluation.

## Clone and install

Python 3.10 or newer is required.

```bash
git clone <repository-url>
cd aigct-support
python3 -m venv .venv_aigs
source .venv_aigs/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run

```bash
python steps/01_cohort.py --help
python llm_vep/compare_runs.py --help
python llm_vep/submit_variants.py --help
```

Set an OpenRouter key only in your shell or local environment; never commit it:

```bash
export OPENROUTER_API_KEY="your-key"
aigct-submit-variants variants.csv scored_variants.csv --disease-area CANCER
```

The input CSV must contain `GENOME_ASSEMBLY`, `CHROMOSOME`, `POSITION`, `REFERENCE_NUCLEOTIDE`, and `ALTERNATE_NUCLEOTIDE`. Optional metadata can be supplied with `--variant-csv`.

See [LLM VEP usage](llm_vep/README.md).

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
