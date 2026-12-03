"""R-REBEL as a subclass of TRL's GRPOTrainer.

Only two things change relative to GRPO:
  1. the loss: for every pair of completions (i, j) of the same prompt,
         d( beta * [h_i - h_j] - [a_i - a_j] ),   h = sum_t log pi(y_t) - log pi_ref(y_t),
     averaged over pairs, with a = TRL's group-standardized advantage
     ((r - mean) / (std + 1e-4), Bessel-corrected std) and d = Huber (delta 1),
     l1 or l2. This is losses/loss_functions.py's rrebel_<d>_std loss.
  2. the reference is the policy itself, copied every `rrebel_lag` optimizer
     steps (TRL's SyncRefModelCallback with mixup alpha 1).
Generation, reward scoring, group standardization, batching and optimization
are TRL's code, shared with the GRPO baseline.

GRPOTrainer creates and evaluates its reference model only when its KL weight
`beta` is nonzero, so RRebelConfig sets beta to 1.0; that value is never used,
because the GRPO loss that would read it is replaced.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.utils import split_tensor_dict


@dataclass
class RRebelConfig(GRPOConfig):
    rrebel_beta: float = field(default=0.5, metadata={"help": "Scale of the log-ratio in the regression."})
    rrebel_loss: str = field(default="huber", metadata={"help": "huber, l1 or l2."})
    rrebel_huber_delta: float = field(default=1.0)
    rrebel_lag: int = field(default=50, metadata={"help": "Optimizer steps between reference copies (K)."})

    def __post_init__(self):
        self.beta = 1.0  # makes TRL build and score the reference; the GRPO KL term is not used
        # The vLLM-vs-trainer importance ratio corrects GRPO's on-policy surrogate; the
        # regression loss never reads it, so skip the extra forward pass that computes it.
        self.vllm_importance_sampling_correction = False
        self.sync_ref_model = True
        self.ref_model_mixup_alpha = 1.0
        self.ref_model_sync_steps = self.rrebel_lag
        super().__post_init__()


def rrebel_pairwise_loss(seq_logratio, advantages, group_size, beta, kind="huber", delta=1.0):
    """seq_logratio, advantages: [n] with whole groups of `group_size` in consecutive rows."""
    h = beta * seq_logratio.view(-1, group_size)
    a = advantages.view(-1, group_size).to(h.dtype)
    i, j = torch.triu_indices(group_size, group_size, offset=1, device=h.device)
    inp, tgt = h[:, i] - h[:, j], a[:, i] - a[:, j]
    if kind == "huber":
        loss = F.huber_loss(inp, tgt, delta=delta)
    elif kind == "l1":
        loss = F.l1_loss(inp, tgt)
    elif kind == "l2":
        loss = F.mse_loss(inp, tgt)
    else:
        raise ValueError(kind)
    return loss, (inp - tgt).abs().mean().detach()


def group_shuffle(batch, group_size):
    """Shuffle whole groups (not rows) so a split into micro-batches keeps every group intact."""
    n = len(next(v for v in batch.values() if v is not None and not (torch.is_tensor(v) and v.ndim == 0)))
    perm = (torch.randperm(n // group_size)[:, None] * group_size + torch.arange(group_size)).flatten()

    def permute(v):
        if v is None or (torch.is_tensor(v) and v.ndim == 0):
            return v
        return v[perm] if torch.is_tensor(v) else [v[k] for k in perm]
    return {k: permute(v) for k, v in batch.items()}


class RRebelTrainer(GRPOTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        a = self.args
        if self.accelerator.num_processes != 1:
            raise NotImplementedError("RRebelTrainer assumes one process (groups must not be split across GPUs)")
        if a.per_device_train_batch_size % self.num_generations:
            raise ValueError("per_device_train_batch_size must hold whole groups")

    def _prepare_inputs(self, generation_batch):
        # GRPOTrainer._prepare_inputs with a group-level shuffle in place of the row-level one.
        if not self.model.training:
            return self._generate_and_score_completions(generation_batch)
        generate_every = self.args.steps_per_generation * self.num_iterations
        if self._step % generate_every == 0 or self._buffered_inputs is None:
            batch = self._generate_and_score_completions(generation_batch)
            batch = group_shuffle(batch, self.num_generations)
            self._buffered_inputs = split_tensor_dict(batch, self.args.steps_per_generation)
        return self._buffered_inputs[self._step % self.args.steps_per_generation]

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        per_token_logps, _, _ = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, completion_ids.size(1),
            sampling_mask=inputs.get("sampling_mask"))
        mask = completion_mask.to(per_token_logps.dtype)
        seq_logratio = ((per_token_logps - inputs["ref_per_token_logps"]) * mask).sum(-1)
        a = self.args
        loss, residual = rrebel_pairwise_loss(seq_logratio, inputs["advantages"], self.num_generations,
                                              a.rrebel_beta, a.rrebel_loss, a.rrebel_huber_delta)
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["rrebel/pair_residual"].append(residual.item())
        self._metrics[mode]["rrebel/seq_logratio_abs"].append(seq_logratio.detach().abs().mean().item())
        self._metrics[mode]["rrebel/loss"].append(loss.detach().item())
        normalizer = self.current_gradient_accumulation_steps if mode == "train" else 1.0
        return loss / normalizer
