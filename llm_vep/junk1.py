import submit_variants
import pandas as pd

input_path = "../aigct_data1/repo1/data/ADRD/variant_effect_label.csv"
out_path = "llm_vep/data/ADRD_claude_sonnet_55_1.csv"

df = pd.read_csv(out_path)

df.drop_duplicates(
    subset=[
        "GENOME_ASSEMBLY",
        "CHROMOSOME",
        "POSITION",
        "REFERENCE_NUCLEOTIDE",
        "ALTERNATE_NUCLEOTIDE",
    ],
    inplace=True,
)

print(len(df))
