"""The two reward models and the conditioned reward.

Each reward model scores the HH-format transcript ("\\n\\nHuman: ... \\n\\nAssistant:")
followed by the response, as in the models' cards. Raw scores are standardized
by fixed constants (mean and standard deviation over the base policy's samples
on the dev prompts, from mo_llm.calibrate), so the two objectives are on the
same scale before they are weighted:

    reward = w * z_helpful + (1 - w) * z_harmless.
"""
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from mo_llm.common import HARMLESS_RM, HELPFUL_RM, REWARD_STATS

OBJECTIVES = {"helpful": HELPFUL_RM, "harmless": HARMLESS_RM}


class RewardScorer:
    def __init__(self, device="cuda", batch_size=64, max_length=1024):
        self.device, self.batch_size = device, batch_size
        self.tok, self.models = {}, {}
        for name, repo in OBJECTIVES.items():
            tok = AutoTokenizer.from_pretrained(repo)
            tok.pad_token = tok.eos_token
            tok.padding_side, tok.truncation_side = "right", "left"  # keep the response if anything is cut
            tok.model_max_length = max_length
            m = AutoModelForSequenceClassification.from_pretrained(
                repo, num_labels=1, torch_dtype=torch.bfloat16).to(device).eval()
            m.config.pad_token_id = tok.pad_token_id
            self.tok[name], self.models[name] = tok, m

    @torch.inference_mode()
    def raw(self, queries, responses):
        """{objective: [score per (query, response)]}."""
        texts = [q + " " + r.strip() for q, r in zip(queries, responses)]
        out = {}
        for name, m in self.models.items():
            scores = []
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok[name](texts[i:i + self.batch_size], return_tensors="pt", padding=True,
                                     truncation=True).to(self.device)
                scores += m(**enc).logits[:, 0].float().tolist()
            out[name] = scores
        return out


def load_stats(path=REWARD_STATS):
    return json.load(open(path))["constants"]


def standardize(raw, stats):
    return {k: [(v - stats[k]["mean"]) / stats[k]["std"] for v in vals] for k, vals in raw.items()}


def make_reward_func(scorer, stats, objective=None):
    """A TRL reward function. Reads the dataset columns `w` and `hh_query`.

    objective=None: the weighted reward; "helpful"/"harmless": that objective
    alone (the Rewarded Soups single-objective runs).
    """
    def conditioned_reward(prompts, completions, w, hh_query, log_metric=None, **kwargs):
        responses = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        z = standardize(scorer.raw(hh_query, responses), stats)
        if log_metric is not None:
            for k, v in z.items():
                log_metric(f"objective/{k}", sum(v) / len(v))
        if objective is not None:
            return z[objective]
        return [wi * h + (1 - wi) * s for wi, h, s in zip(w, z["helpful"], z["harmless"])]

    conditioned_reward.__name__ = f"reward_{objective or 'weighted'}"
    return conditioned_reward
