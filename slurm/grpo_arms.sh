# Arm -> "ALGO ALGO_ARGS" for training AND evaluation (sourced by train_*.slurm
# and eval_full.slurm, so the two can never disagree; ScoreLossModule is built
# from these args even for eval, and an arm's sampler (top_k) is also the one
# its curve must be evaluated with).
#
# Paper arms (v4-v6):
#   rrebel_l1_std / rrebel_huber_std   no extra args
#   grpo_ent      KL 0.04 to the (uniform) initial policy + entropy 0.01
#   grpo_baseref  KL 0.04 to the pretrained distilgpt2
# Both paper GRPO arms have the SAMPLER MISMATCH (top-200 sampling, full-softmax
# log-probs; README "Known issue"). They pin grpo_logp_topk=0 only so the v3-v6
# runs stay reproducible. Do NOT use them as the GRPO baseline in new
# experiments: use gs_trl200 (best GRPO in the 2026-12 Yelp screen).
# GRPO screen arms (2026-12-02, after the GRPO audit; Yelp, expectation floor).
# All but the last two sample from the FULL policy (top_k=0, TRL's default), so
# log-probs, KL and entropy are consistent with the sampler:
#   gs_trl       TRL GRPOTrainer defaults: no KL, no entropy, 1 update/rollout
#   gs_dsm       DeepSeekMath: k3 KL 0.04 to a competent reference (base LM)
#   gs_klfull    same, with the exact per-token KL instead of k3
#   gs_verl      verl defaults: k3 KL 0.001 to the reference, 4 updates/rollout
#   gs_dapo      DAPO-style: no KL, 4 updates/rollout, clip-higher 0.28
#   gs_drgrpo    Dr. GRPO: no KL, no std normalization
#   gs_ent200    the paper's GRPO + entropy, made consistent: top-200 sampler
#                with log-probs renormalized over it, exact KL to the init policy
#   gs_trl200    TRL defaults on R-REBEL's top-200 sampler (consistent log-probs)
arm_args() {
    local base="grpo_ref_sync_steps=0"
    case "$1" in
        rrebel_l1_std|rrebel_huber_std|rrebel_l2|rrebel_l1_ent) echo "$1" ;;
        grpo_ent)     echo "grpo grpo_logp_topk=0 grpo_beta=0.04 $base grpo_ent_coef=0.01" ;;
        grpo_baseref) echo "grpo grpo_logp_topk=0 grpo_beta=0.04 $base grpo_ent_coef=0.0 grpo_ref_mode=base_lm" ;;
        gs_trl)       echo "grpo top_k=0 grpo_beta=0.0 grpo_ent_coef=0.0" ;;
        gs_dsm)       echo "grpo top_k=0 grpo_beta=0.04 $base grpo_ref_mode=base_lm" ;;
        gs_klfull)    echo "grpo top_k=0 grpo_beta=0.04 $base grpo_ref_mode=base_lm grpo_kl=full" ;;
        gs_verl)      echo "grpo top_k=0 grpo_beta=0.001 $base grpo_ref_mode=base_lm grpo_updates=4" ;;
        gs_dapo)      echo "grpo top_k=0 grpo_beta=0.0 grpo_updates=4 grpo_clip_high=0.28" ;;
        gs_drgrpo)    echo "grpo top_k=0 grpo_beta=0.0 grpo_scale_rewards=false" ;;
        gs_ent200)    echo "grpo grpo_logp_topk=200 grpo_beta=0.04 $base grpo_kl=full grpo_ent_coef=0.01" ;;
        gs_trl200)    echo "grpo grpo_logp_topk=200 grpo_beta=0.0" ;;
        *) echo "unknown arm $1" >&2; return 1 ;;
    esac
}
GS_ARMS=(gs_trl gs_dsm gs_klfull gs_verl gs_dapo gs_drgrpo gs_ent200 gs_trl200)
