# Task presets for campaign v6 (sourced by train_v6.slurm and eval_full.slurm).
# Each task: a source style, a classifier for the TARGET style (its own label
# name), and content preservation by BERTScore -- data from analysis/prepare_tasks.py.
# lower_outputs=false: the Yelp data is lower-cased, these are not, and the
# formality / Shakespeare classifiers are case-sensitive.
# Repo root from this file's own location, so the tracked Shakespeare
# classifier (Git LFS) resolves in any checkout.
_TASKS_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
task_args() {
    case "$1" in
        paradetox)      echo "dataset=paradetox style_classifier_path=s-nlp/roberta_toxicity_classifier style_tokenizer=null style_target_label=neutral lower_outputs=false" ;;
        formality)      echo "dataset=formality style_classifier_path=s-nlp/roberta-base-formality-ranker style_tokenizer=null style_target_label=formal lower_outputs=false" ;;
        shakespeare_xu) echo "dataset=shakespeare_xu style_classifier_path=${_TASKS_REPO}/style_classifiers/shakespeare-xu-bert-base-cased style_tokenizer=null style_target_label=shakespeare lower_outputs=false" ;;
        *) echo "unknown task $1" >&2; return 1 ;;
    esac
}
V6_TASKS=(paradetox formality shakespeare_xu)
