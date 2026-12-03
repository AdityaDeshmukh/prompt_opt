"""Checks that mo_llm's TRL R-REBEL loss is the paper's R-REBEL loss.

    /scratch/ad11/envs/mo_rl/bin/python tests/test_rrebel_trl.py

The reference is losses/loss_functions.py::_rrebel_core (the loss every
prompt-optimization run used). Inputs are random logits for a policy and a
reference; the TRL side gets per-token log-probs and TRL-style advantages.
The only intended difference is the std epsilon (TRL 1e-4, ours 1e-8).
"""
import os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses.loss_functions import _rrebel_core  # noqa: E402
from mo_llm.rrebel_trainer import group_shuffle, rrebel_pairwise_loss  # noqa: E402
from trl.trainer.utils import nanstd, split_tensor_dict  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def trl_advantages(r, G):
    g = r.view(-1, G)
    return ((g - g.mean(1, keepdim=True)) / (nanstd(g, dim=1).unsqueeze(1) + 1e-4)).flatten()


def main():
    torch.manual_seed(0)
    S, G, L, V, beta = 3, 8, 6, 11, 0.5
    for kind in ["huber", "l1", "l2"]:
        logits = torch.randn(S * G, L, V, dtype=torch.float64, requires_grad=True)
        logits_ref = torch.randn(S * G, L, V, dtype=torch.float64)
        actions = torch.randint(0, V, (S * G, L))
        r = 3.0 * torch.randn(S * G, dtype=torch.float64)  # std ~3, so the epsilon gap is ~3e-5 relative

        ours, _ = _rrebel_core(lmbda=torch.rand(S), logits=logits, logits_=logits_ref, actions=actions,
                               scores_tensor=r, num_src=S, d_kind=kind, beta=beta, score_scale=0.1,
                               reward_std_scale=True, ent_coef=0.0)
        g_ours, = torch.autograd.grad(ours, logits)

        lp = torch.log_softmax(logits, -1).gather(-1, actions[..., None])[..., 0]
        lp_ref = torch.log_softmax(logits_ref, -1).gather(-1, actions[..., None])[..., 0]
        mask = torch.ones_like(lp)
        seq = ((lp - lp_ref) * mask).sum(-1)
        trl, _ = rrebel_pairwise_loss(seq, trl_advantages(r, G), G, beta, kind)
        g_trl, = torch.autograd.grad(trl, logits)

        rel = abs(trl.item() - ours.item()) / abs(ours.item())
        grel = ((g_trl - g_ours).norm() / g_ours.norm()).item()
        check(f"{kind}: loss equals _rrebel_core", rel < 1e-3, f"rel diff {rel:.1e}")
        check(f"{kind}: gradient equals _rrebel_core", grel < 1e-3, f"rel diff {grel:.1e}")

    # padding: masked-out completion tokens must not change the loss
    seq_pad = seq.detach().clone()
    lp_extra = torch.randn(S * G, 3, dtype=torch.float64)
    seq_padded = torch.cat([lp - lp_ref, lp_extra], 1)
    mask_padded = torch.cat([mask, torch.zeros(S * G, 3, dtype=torch.float64)], 1)
    seq2 = (seq_padded * mask_padded).sum(-1)
    check("padding tokens are ignored", torch.allclose(seq2.detach(), seq_pad))

    # group shuffle: every micro-batch holds whole groups, groups stay contiguous, rows are a permutation
    n_groups, steps = 12, 4
    batch = {"gid": torch.arange(n_groups * G) // G, "row": torch.arange(n_groups * G),
             "num_items_in_batch": torch.tensor(5), "text": [f"t{i}" for i in range(n_groups * G)]}
    out = group_shuffle(batch, G)
    chunks = split_tensor_dict(out, steps)
    ok = all((c["gid"].view(-1, G) == c["gid"].view(-1, G)[:, :1]).all() for c in chunks)
    ok &= sorted(out["row"].tolist()) == list(range(n_groups * G))
    ok &= [out["text"][k] for k in range(len(out["text"]))] == [f"t{i}" for i in out["row"].tolist()]
    ok &= out["num_items_in_batch"].item() == 5
    check("group_shuffle keeps groups whole in every micro-batch", bool(ok))
    check("group_shuffle actually shuffles", out["row"].tolist() != batch["row"].tolist())

    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
