SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=ADRD
export DISEASE_AREA="Alzheimer’s Disease and Related Dementias"
export OUT_MODE=overwrite
export OUT_SUFFIX=gpt6_luna_2
export SCORE_SOURCE=OAGPT6LUNA
export MODEL=openai/gpt-6-luna
. $SCRIPT_DIR/run_prompt.sh
