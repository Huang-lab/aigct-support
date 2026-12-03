from pathlib import Path

import pandas as pd


data_dir = Path(__file__).resolve().parent / "data"
input_path = data_dir / "clinvar_prompts_90pct.jsonl"
output_path = data_dir / "clinvar_prompts_90pct.csv"

df = pd.read_json(input_path, lines=True)
df = df.rename(
    columns={
        "chrom": "CHROMOSOME",
        "pos": "POSITION",
        "ref": "REFERENCE_NUCLEOTIDE",
        "alt": "ALTERNATE_NUCLEOTIDE",
    }
)
df["GENOME_ASSEMBLY"] = "hg38"
df = df[
    [
        "GENOME_ASSEMBLY",
        "CHROMOSOME",
        "POSITION",
        "REFERENCE_NUCLEOTIDE",
        "ALTERNATE_NUCLEOTIDE",
    ]
]

df.to_csv(output_path, index=False)
