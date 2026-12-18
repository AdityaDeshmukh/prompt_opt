# NVwulf task presets: every task of slurm/tasks.sh, unchanged, plus the E4
# summarization task. Sourced by train_nvwulf.slurm, eval_full_nvwulf.slurm
# and e4_empty_hint.slurm in place of slurm/tasks.sh (which stays untouched).
#
# summ_cnndm (E4, results/nvwulf/E4/pilot_report.md): CNN/DailyMail articles of
# 50-400 words (experiments/e4_prepare_data.py); quality = BERTScore F1 x 100
# vs the reference, x2 and capped at 100; brevity = 100*(1 - min(words/50, 1));
# Qwen2.5-1.5B-Instruct in chat format with the `summ` instruction preset.
# The task LM settings live here (not in NV_EXTRA) so that training, the final
# eval and the empty-hint point cannot disagree.
source "$NV_REPO/slurm/tasks.sh"
eval "_v6_$(declare -f task_args)"

task_args() {
    case "$1" in
        summ_cnndm) echo "task_type=summarization dataset=summ_cnndm summ_l_max=50 summ_quality_scale=2 summ_max_new_tokens=256 lower_outputs=false task_lm=Qwen/Qwen2.5-1.5B-Instruct task_lm_chat=true task_instruction=summ" ;;
        *) _v6_task_args "$1" ;;
    esac
}
