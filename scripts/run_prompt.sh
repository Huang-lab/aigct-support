SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
filename_prefix="job_run_prompt_$(date +%Y%m%d_%H%M%S)"
outfile="${filename_prefix}.out"
errfile="${filename_prefix}.err"
bsub -J job_run_prompt -oo $outfile -eo $errfile < $SCRIPT_DIR/run_prompt.lsf