SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK=ADRD
export DISEASE_AREA="Alzheimer’s Disease and Related Dementias"
export OUT_MODE=overwrite
export OUT_SUFFIX=muse_ember_11_1
export SCORE_SOURCE=MEMUSEM11
export MODEL=meta/muse-ember-1.1:free
. $SCRIPT_DIR/run_prompt.sh
