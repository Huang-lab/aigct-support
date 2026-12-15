SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=CANCER
export DISEASE_AREA="cancer"
export OUT_MODE=append
export OUT_SUFFIX=gpt6_luna_1
export SCORE_SOURCE=OAGPT6LUNA
export MODEL=openai/gpt-6-luna
. $SCRIPT_DIR/run_prompt.sh
