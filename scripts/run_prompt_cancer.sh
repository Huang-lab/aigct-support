SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=CANCER
export DISEASE_AREA="cancer"
export OUT_MODE=overwrite
export OUT_SUFFIX=1
. $SCRIPT_DIR/run_prompt.sh
