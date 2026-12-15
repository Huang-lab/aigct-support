SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=CLINVAR
export DISEASE_AREA="GENERAL"
export OUT_MODE=overwrite
export OUT_SUFFIX=claude_sonnet_55_1
export SCORE_SOURCE=ANCLSON55
export MODEL=anthropic/claude-sonnet-5.5
. $SCRIPT_DIR/run_prompt.sh
