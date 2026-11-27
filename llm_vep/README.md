# LLM VEP scoring

This helper submits a CSV of single-point variants to OpenRouter and asks the model to return a normalized pathogenicity score between 0.0 and 1.0.

## Required input columns

The input CSV must include:

- `GENOME_ASSEMBLY`
- `CHROMOSOME`
- `POSITION`
- `REFERENCE_NUCLEOTIDE`
- `ALTERNATE_NUCLEOTIDE`

It may include additional columns; they are preserved in the output file.

## Installation

clone the repository: https://github.com/Huang-lab/aigct-support

After cloning:

```bash
cd aigct-support
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```



## Usage

Install the aigct data repository directory tree installed in some directory which
we will call $AIGCT_DATA. In the example below we will be running against the
variants in the CLINVAR task.

```bash
export OPENROUTER_API_KEY="your_api_key_here"

python llm_vep/submit_variants.py $AIGCT_DATA/data/CLINVAR/variant_effect_label.csv $AIGCT_DATA/data/variant.csv scored_variants1.csv --model anthropic/claude-sonnet-5.5 --temperature 0.1 --batch-size 1 --score-source ANCLSON55 --chunks-per-openrouter-batch 1 --api-mode sync --output-mode overwrite
```

The script writes to a subdirectory off the current directory. In this case to:

```text
llm_vep/data/scored_variants.csv
```

The output CSV contains the same input columns plus a final `score` column.

The program takes other command line parameters and other values for the parameters specified above but they have not been tested so be wary.


## Some Optional arguments

- `--disease-area`: set to `GENERAL` or a disease context such as `CANCER`.
- `--model`: OpenRouter model name (defaults to `openai/gpt-4o-mini`).
- `--temperature`: sampling temperature.
- `--api-key`: pass the API key directly instead of using the environment variable.

## Notes

- All variants are treated as single-point substitutions.
- The output score is normalized to the range `[0, 1]`.
- The script preserves the input columns and appends `score` as the last column.
