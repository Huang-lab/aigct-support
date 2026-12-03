SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=CLINVAR
export DISEASE_AREA="GENERAL"
export OUT_MODE=overwrite
export OUT_SUFFIX=1
. $SCRIPT_DIR/run_prompt.sh
