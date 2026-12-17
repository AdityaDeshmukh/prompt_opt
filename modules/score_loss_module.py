import os
import torch
import copy
from typing import Optional, List, Dict, Any, Union, Tuple
from omegaconf import DictConfig
from models import BaseModel
from modules import BaseScoreModule
from scores import BaseScore
from utils import utils
from losses import *
from losses.loss_functions import topk_support_mask, get_per_token_log_prob

_MEM_DEBUG = os.environ.get('MEM_DEBUG', '0') == '1'


def _mem_report(tag: str) -> None:
    if not _MEM_DEBUG or not torch.cuda.is_available():
        return
    parts = []
    for d in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(d) / 1e9
        peak = torch.cuda.max_memory_allocated(d) / 1e9
        parts.append(f"cuda:{d} alloc={alloc:.1f}G peak={peak:.1f}G")
    print(f"[MEM] {tag}: " + " | ".join(parts), flush=True)


ALGOS = {
            # legacy losses (kept for checkpoint/back compatibility)
            "plgo": plgo_loss,
            "plgo_b": plgo_b_loss,
            "grpo_legacy": grpo_loss,
            "drgo": drgo_loss,
            "drgo_new": drgo_new_loss,
            "drgo_regularized": drgo_regularized_loss,
            "kl": kl_ub_loss,
            "drgo_cauchy": drgo_cauchy_loss,
            "l1": drgo_l1_loss,
            # unified family: identical reward scaling, selectable d, epsilon-
            # guarded std scaling, optional entropy bonus (see loss_functions)
            "grpo": grpo_v2_loss,
            "rrebel_l2": make_rrebel_loss('l2', reward_std_scale=False,
                                          use_entropy=False),
            "rrebel_l1_std": make_rrebel_loss('l1', reward_std_scale=True,
                                              use_entropy=False),
            "rrebel_l1_ent": make_rrebel_loss('l1', reward_std_scale=True,
                                              use_entropy=True),
            "rrebel_huber_std": make_rrebel_loss('huber', reward_std_scale=True,
                                                 use_entropy=False),
        }
class ScoreLossModule(BaseScoreModule):
    def __init__(
        self,
        model: BaseModel,
        score: Optional[BaseScore],
        config: "DictConfig"
    ):
        super().__init__()
        # Initialize self._model and self._score
        assert not (config.top_k is not None and config.top_p < 1.0), \
               "Only one of top_k or top_p should be selected"
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        self._model = model
        print("Number of parameters:", sum(p.numel() for p in model.parameters()))
        self._ref_model = copy.deepcopy(self._model)
        for param in self._ref_model.parameters():
            param.requires_grad = False

        self._score = score

        self.eval_decode: str = config.get('eval_decode', 'top3')
        assert self.eval_decode in ('top3', 'argmax', 'sample'), self.eval_decode
        self._top_k: Optional[int] = config.top_k
        self._top_p: float = config.top_p
        self._num_beams: int = config.num_beams
        self.num_repeats: int = config.num_repeats
        self.update_steps: int = config.update_steps
        self.algo: str = config.algo

        # loss hyperparameters (shared across the unified family)
        self.beta: float = float(config.get('beta', 0.5))
        self.score_scale: float = float(config.get('score_scale', 0.1))
        self.ent_coef: float = float(config.get('ent_coef', 0.01))
        self.huber_delta: float = float(config.get('huber_delta', 1.0))
        grpo_beta = float(config.get('grpo_beta', 0.0))
        # How often the KL reference is re-anchored to the current policy.
        # R-REBEL *requires* a short-lag ref -- that is REBEL's construction
        # (it regresses the logratio against reward differences w.r.t. the
        # recent policy), so it keeps update_steps.
        # GRPO does NOT. Sharing update_steps=150 made GRPO's trust region
        # inert: a hard deepcopy zeroes the KL *and its gradient* at every
        # refresh, so with ~80 refreshes over a 12k run the policy/ref drift
        # stayed ~1% while total drift from init was unbounded -> entropy
        # collapse inside 500 steps (2-19 distinct prompts vs R-REBEL's ~97).
        # Reference practice: TRL GRPOTrainer defaults sync_ref_model=False
        # (fixed anchor) and, when enabled, syncs every 512 steps with a SOFT
        # TR-DPO mixup rather than a hard copy; verl and OpenRLHF keep the ref
        # frozen; DeepSeekMath Alg.1 re-anchors once per OUTER iteration
        # (~2x per run), not per inner step. 0 = never re-anchor (default).
        self.ref_sync_steps: int = self.update_steps
        if self.algo == 'grpo':
            self.beta = grpo_beta
            self.ref_sync_steps = int(config.get('grpo_ref_sync_steps', 0))
            # entropy bonus is opt-in for grpo and defaults OFF, so the
            # baseline stays plain GRPO; ent_coef (0.01) belongs to the
            # rrebel *_ent variant and must not leak in implicitly.
            self.ent_coef = float(config.get('grpo_ent_coef', 0.0))
            print(f"NOTE: algo=grpo -> grpo_v2_loss (eps-guarded std, "
                  f"beta={self.beta}, ent_coef={self.ent_coef}, "
                  f"ref_sync_steps={self.ref_sync_steps} "
                  f"[0=fixed anchor]). Use algo=grpo_legacy for pre-2026-07.")
        # ref teacher-forcing is skipped when the loss never reads logits_
        self._needs_ref = not (self.algo == 'grpo' and grpo_beta == 0.0)
        # Standard-GRPO options (2026-12-02 audit; defaults = original loss):
        #   grpo_kl          'k3' (DeepSeekMath estimator) | 'full' (exact per-token KL)
        #   grpo_logp_topk   0 = full-softmax log-probs; k = renormalize over the
        #                    top-k support tokens were sampled from (consistent
        #                    with top_k sampling). Alternatively train with top_k=0.
        #   grpo_updates     gradient steps per rollout (>1: live clipped ratio,
        #                    as in verl / DAPO); grpo_clip_high = DAPO clip-higher
        #   grpo_scale_rewards  false = Dr. GRPO (no std normalization)
        self.grpo_kl: str = str(config.get('grpo_kl', 'k3'))
        # grpo_logp_topk default (null) = the sampler's top_k, so GRPO's log-probs
        # are those of the distribution tokens were actually sampled from. 0 is
        # the ORIGINAL GRPO of the v3-v6 campaigns: full-softmax log-probs under
        # top-k sampling, which is inconsistent (README, "Known issue"); it is kept
        # only to reproduce those runs and must now be requested explicitly.
        _logp_topk = config.get('grpo_logp_topk', None)
        if _logp_topk is None:
            _logp_topk = (config.get('top_k', 0) or 0) if self.algo == 'grpo' else 0
        self.grpo_logp_topk: int = int(_logp_topk)
        self.grpo_updates: int = int(config.get('grpo_updates', 1))
        self.grpo_clip_high: float = float(config.get('grpo_clip_high', 0.2))
        self.grpo_scale_rewards: bool = bool(config.get('grpo_scale_rewards', True))
        if self.algo != 'grpo':
            assert (self.grpo_kl, self.grpo_logp_topk, self.grpo_updates) == ('k3', 0, 1), \
                "grpo_* options apply to algo=grpo only"
        assert self.grpo_kl in ('k3', 'full'), self.grpo_kl
        assert self.grpo_updates >= 1
        if self.grpo_logp_topk and config.top_k not in (None, 0) \
                and self.grpo_logp_topk != config.top_k:
            raise ValueError("grpo_logp_topk must equal the sampler's top_k")
        # extra (non-first) gradient steps the trainer takes on the cached rollout
        self.extra_updates: int = self.grpo_updates - 1 if self.algo == 'grpo' else 0
        self._rollout: Optional[Dict[str, Any]] = None
        if self.algo == 'grpo' and not self.grpo_logp_topk and config.top_k not in (None, 0):
            print(f"WARNING: GRPO with full-softmax log-probs but top_k={config.top_k} "
                  f"sampling: the original, MISMATCHED GRPO, kept only to reproduce "
                  f"the v3-v6 runs. For a correct baseline use arm gs_trl200 or "
                  f"leave grpo_logp_topk unset (README, 'Known issue').")
        if self.algo == 'grpo':
            print(f"NOTE: grpo options kl={self.grpo_kl} logp_topk={self.grpo_logp_topk} "
                  f"updates={self.grpo_updates} clip_high={self.grpo_clip_high} "
                  f"scale_rewards={self.grpo_scale_rewards} sampler_top_k={config.top_k}")

        # grpo_ref_mode: what the pinned KL anchor actually IS.
        #   'init'    (default, and what the v3 campaign ran) = the policy at
        #             initialization. Because the adaptor head is initialized
        #             with xavier gain 1e-4, its logits are ~0, so this anchor
        #             is the UNIFORM distribution over the 50257-token vocab
        #             (measured: loss/entropy at step 0 = 10.824904 vs
        #             ln(50257) = 10.824905). beta*KL(pi || Unif) =
        #             beta*(log V - H(pi)), i.e. an entropy bonus up to a
        #             constant -- NOT a trust region. This is why the v3 `grpo`
        #             arm is REINFORCE + entropy rather than GRPO proper.
        #   'base_lm' = the unadapted pretrained backbone's own next-token
        #             distribution (the MLP is skipped on the reference copy
        #             only). A genuine, competent, non-uniform reference, and
        #             the analogue of RLHF's KL-to-SFT.
        self.ref_mode: str = str(config.get('grpo_ref_mode', 'init'))
        if self.ref_mode not in ('init', 'base_lm'):
            raise ValueError(
                f"grpo_ref_mode must be 'init' or 'base_lm', got {self.ref_mode!r}")
        if self.ref_mode == 'base_lm':
            if not self._needs_ref:
                raise ValueError(
                    "grpo_ref_mode=base_lm is meaningless without a KL term; "
                    "set grpo_beta > 0")
            # reach the LMAdaptorModel inside the SinglePromptModel wrapper
            inner = getattr(self._ref_model, '_model', self._ref_model)
            if not hasattr(inner, '_adapted_logits'):
                raise ValueError(
                    "grpo_ref_mode=base_lm: could not find the adaptor model "
                    f"on the reference (got {type(inner).__name__})")
            inner.bypass_adaptor = True
            print("NOTE: grpo_ref_mode=base_lm -> KL anchor is the UNADAPTED "
                  "backbone LM (a real trust region), not the uniform "
                  "init policy.")

    def _pre_steps(self, step: int) -> None:
        # ref_sync_steps <= 0 => fixed anchor: keep the reference captured at
        # __init__ (or restored from the checkpoint, since _ref_model is a
        # registered submodule and round-trips through state_dict, so the
        # anchor survives the 4h resubmit chain).
        if not self._needs_ref or self.ref_sync_steps <= 0:
            return None
        if step % self.ref_sync_steps == 0:
            self._ref_model = copy.deepcopy(self._model)
            for param in self._ref_model.parameters():
                param.requires_grad = False
        return None

    def forward(self, lmbda: torch.tensor, batch: Dict[str, Any]) -> Tuple[Union[torch.Tensor, Dict],
                                                      Dict[str, Any]]:
        loss_list = []
        score_log_list = []
        _loss, scores_log = self._forward(lmbda=lmbda, batch=batch)
        loss_list.append(_loss)
        score_log_list.append(scores_log)

        # https://discuss.pytorch.org/t/get-the-mean-from-a-list-of-tensors/31989/2
        loss = torch.mean(torch.stack(loss_list))
        score_log = utils.unionize_dicts(score_log_list)
        scores_log['lmbda'] = lmbda

        return loss, score_log

    def _forward(
        self,
        lmbda: torch.tensor,
        batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict]:

        (logits, logits_, output_tokens, output_ids, sequence_lengths) = \
                self._decode_sampling(lmbda=lmbda, batch=batch)
        _mem_report("after policy rollout (graph retained)")

        score_tensor, content_tensor, style_tensor, scores_log = \
        self.compute_scores(lmbda = lmbda, batch=batch,
                                output_tokens=output_tokens,
                                mode="train")
        _mem_report("after task-LM generation + scoring")
        loss_func = ALGOS[self.algo]
        loss_kwargs = dict(
            lmbda=lmbda,
            logits=logits,
            logits_=logits_,
            actions=output_ids,
            scores_tensor=score_tensor,
            content_tensor=content_tensor,
            style_tensor=style_tensor,
            num_src=len(batch['source_texts']))
        if self.algo in ('grpo', 'rrebel_l2', 'rrebel_l1_std',
                         'rrebel_l1_ent', 'rrebel_huber_std'):
            loss_kwargs.update(beta=self.beta,
                               score_scale=self.score_scale,
                               ent_coef=self.ent_coef,
                               huber_delta=self.huber_delta)
        if self.algo == 'grpo':
            support = (topk_support_mask(logits.detach(), output_ids, self.grpo_logp_topk)
                       if self.grpo_logp_topk else None)
            loss_kwargs.update(kl_kind=self.grpo_kl, support_mask=support,
                               clip_high=self.grpo_clip_high,
                               scale_rewards=self.grpo_scale_rewards)
            if self.extra_updates > 0:
                # cache the rollout for the trainer's extra clipped updates; the
                # behaviour policy's log-probs are fixed now (PPO's pi_old)
                lp_logits = logits.detach() if support is None else \
                    logits.detach().masked_fill(~support, float('-inf'))
                self._rollout = dict(
                    kwargs={k: (v.detach() if torch.is_tensor(v) and k != 'actions' else v)
                            for k, v in loss_kwargs.items() if k != 'logits'},
                    old_log_p=get_per_token_log_prob(logits=lp_logits, actions=output_ids),
                    tf_batch={**batch, 'sample_ids': output_ids})
        loss, loss_log = loss_func(**loss_kwargs)

        utils.add_prefix_to_dict_keys_inplace(
            scores_log, prefix="scores/")
        utils.add_prefix_to_dict_keys_inplace(
            loss_log, prefix="loss/")
        
        loss_log = utils.unionize_dicts([
            scores_log,
            loss_log
        ])

        return loss, loss_log 

    def extra_update(self) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Loss for one more clipped GRPO step on the cached rollout (same
        samples and rewards; fresh policy logits by teacher forcing)."""
        r = self._rollout
        assert r is not None, "extra_update() needs a cached rollout"
        out = self._model.teacher_forcing(lmbda=r['kwargs']['lmbda'], **r['tf_batch'],
                                          num_repeats=self.num_repeats)
        loss, loss_log = ALGOS[self.algo](logits=out['sample_logits'].contiguous(),
                                          old_log_p=r['old_log_p'], **r['kwargs'])
        return loss, loss_log

    def compute_scores(
        self,
        lmbda: torch.tensor,
        batch: Dict[str, Any],
        output_tokens: List[List[str]],
        to_tensor: bool = True,
        mode: str = "infer"
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        scores_tensor, content_tensor, style_tensor, scores_log = self._score(
            **batch,
            lmbda = lmbda,
            output_tokens=output_tokens,
            to_tensor=to_tensor,
            mode=mode)
        
        scores_tensor = scores_tensor.to(self.device)
        content_tensor = content_tensor.to(self.device) 
        style_tensor = style_tensor.to(self.device)
        #         
        # return content_tensor, style_tensor, scores_log
        return scores_tensor, content_tensor, style_tensor, scores_log

    def infer(
        self,
        lmbda: torch.tensor,
        batch: Dict[str, Any]
    ) -> Dict[str, Union[torch.Tensor, torch.LongTensor, List[List[str]]]]:
        # eval_decode: 'top3'   = legacy, one draw from the top-3-truncated policy
        #              'argmax' = true greedy prompt
        #              'sample' = one draw from the TRAINING sampler (top_k), so
        #                         that averaging rows estimates E_{z~pi}[.], the
        #                         expectation the objective is defined over
        if self.eval_decode == 'sample':
            return self._model.generate(**batch,
                                        lmbda=lmbda,
                                        do_sample=True,
                                        top_k=self._top_k,
                                        top_p=self._top_p,
                                        num_beams=self._num_beams,
                                        num_repeats=self.num_repeats,
                                        infer=True)
        return self._model.generate(**batch,
                                    lmbda=lmbda,
                                    do_sample=False,
                                    top_k=3,
                                    top_p=self._top_p,
                                    num_beams=self._num_beams,
                                    num_repeats = self.num_repeats,
                                    infer=True,
                                    argmax=(self.eval_decode == 'argmax'))

    def _decode_sampling(
        self,
        lmbda: torch.tensor,
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[str]],
               torch.LongTensor, torch.LongTensor]:
        
        outputs = self._model.generate(**batch,
                                       lmbda=lmbda,
                                       do_sample=True,
                                       top_k=self._top_k,
                                       top_p=self._top_p,
                                       num_beams=self._num_beams,
                                       num_repeats = self.num_repeats)

        if self._needs_ref:
            batch_ = {k: v for k, v in batch.items()}
            batch_.update(outputs)
            outputs_ = self._ref_model.teacher_forcing(
                lmbda=lmbda, **batch_, num_repeats=self.num_repeats)
            ref_logits = outputs_['sample_logits'].contiguous()
        else:
            ref_logits = outputs['sample_logits'].detach()

        return (outputs['sample_logits'].contiguous(),
                ref_logits,
                outputs['sample_tokens'],
                outputs['sample_ids'].contiguous(),
                outputs['sample_lengths'].contiguous())