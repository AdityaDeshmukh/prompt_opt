"""CPU checks for the grpo_v2_loss options added 2026-12-02 (consistent sampling,
exact KL, multi-update clip, Dr. GRPO). Defaults must reproduce the original loss
bit-for-bit. Run from the repo root:
    /u/ad11/miniconda3/envs/prompt_opt_v3/bin/python tests/test_grpo_options.py
"""
import importlib.util, sys, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import losses.loss_functions as new
import subprocess, tempfile
# the loss as it was before the 2026-12-02 options (commit e77c326), straight from git
_ref = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
_ref.write(subprocess.run(["git", "show", "e77c326:losses/loss_functions.py"], capture_output=True, text=True, check=True).stdout); _ref.close()
spec = importlib.util.spec_from_file_location("orig", _ref.name); orig = importlib.util.module_from_spec(spec)
sys.modules["orig"] = orig; spec.loader.exec_module(orig)
torch.manual_seed(0)
S, G, L, V = 3, 16, 5, 50
N = S * G
fails = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"); (None if ok else fails.append(name))
def batch():
    logits = torch.randn(N, L, V, dtype=torch.float64, requires_grad=True)
    ref = torch.randn(N, L, V, dtype=torch.float64)
    acts = torch.randint(0, V, (N, L)); r = torch.randn(N, dtype=torch.float64) * 7
    return logits, ref, acts, r
common = lambda lg, ref, a, r: dict(lmbda=torch.zeros(S), logits=lg, logits_=ref, actions=a, scores_tensor=r,
                                    content_tensor=None, style_tensor=None, num_src=S)
# 1. defaults reproduce the original loss and gradient exactly
for beta, ent in [(0.0, 0.0), (0.04, 0.0), (0.04, 0.01)]:
    lg, ref, a, r = batch()
    l1, _ = orig.grpo_v2_loss(**common(lg, ref, a, r), beta=beta, ent_coef=ent); g1, = torch.autograd.grad(l1, lg)
    l2, _ = new.grpo_v2_loss(**common(lg, ref, a, r), beta=beta, ent_coef=ent); g2, = torch.autograd.grad(l2, lg)
    check(f"defaults == original (beta={beta}, ent={ent})", torch.equal(l1, l2) and torch.equal(g1, g2))
# 2. support mask: log-probs are those of the top-k truncated sampler
k = 7; lg, ref, a, r = batch()
with torch.no_grad():
    kth = lg.topk(k, -1).values[..., -1:]
    trunc = lg.masked_fill(lg < kth, float("-inf"))
    a = torch.distributions.Categorical(logits=trunc).sample()
mask = new.topk_support_mask(lg.detach(), a, k)
lp = new.get_per_token_log_prob(lg.masked_fill(~mask, float("-inf")), a)
lp_true = torch.log_softmax(trunc, -1).gather(-1, a.unsqueeze(-1)).squeeze(-1)
check("support log-probs == truncated-sampler log-probs", torch.allclose(lp, lp_true), f"{(lp-lp_true).abs().max():.1e}")
loss, log = new.grpo_v2_loss(**common(lg, ref, a, r), beta=0.04, ent_coef=0.01, kl_kind="full", support_mask=mask)
g, = torch.autograd.grad(loss, lg)
check("support path finite (loss, grad)", torch.isfinite(loss) and torch.isfinite(g).all())
check("no gradient outside the support", bool((g.masked_select(~mask) == 0).all()))
# 3. exact KL matches a direct computation
lg, ref, a, r = batch()
p, q = torch.softmax(lg, -1), torch.softmax(ref, -1)
kl_true = (p * (p.log() - q.log())).sum(-1)
check("full KL == sum p log(p/q)", torch.allclose(new._kl_from_logits(lg, ref), kl_true))
# k3 on samples FROM pi estimates the same KL (unbiased), on samples from a truncated sampler it does not
pr = torch.softmax(lg[0, 0].detach(), -1); qr = torch.softmax(ref[0, 0], -1)
x = torch.multinomial(pr, 200000, replacement=True); lr_ = (qr[x] / pr[x]).log()
k3 = (lr_.exp() - lr_ - 1).mean(); klx = (pr * (pr.log() - qr.log())).sum()
check("k3 unbiased under on-policy sampling", abs(k3 - klx) < 0.02, f"{k3:.4f} vs {klx:.4f}")
# 4. old_log_p == current log-probs reproduces the single-update loss
lg, ref, a, r = batch()
l1, _ = new.grpo_v2_loss(**common(lg, ref, a, r), beta=0.04); g1, = torch.autograd.grad(l1, lg)
old = new.get_per_token_log_prob(lg.detach(), a)
l2, _ = new.grpo_v2_loss(**common(lg, ref, a, r), beta=0.04, old_log_p=old); g2, = torch.autograd.grad(l2, lg)
check("old_log_p = current -> single-update loss", torch.allclose(l1, l2) and torch.allclose(g1, g2))
# clip binds once the ratio leaves [1-eps_lo, 1+eps_hi]: tokens beyond the clip get no surrogate gradient
lg2 = (lg.detach() + 3 * torch.randn_like(lg)).requires_grad_(True)
l3, log3 = new.grpo_v2_loss(**common(lg2, ref, a, r), beta=0.0, old_log_p=old, clip_high=0.28)
check("clip_frac reported and positive when the policy moved", float(log3["clip_frac"]) > 0, f"{float(log3['clip_frac']):.2f}")
# 5. Dr. GRPO: advantages are mean-centred rewards
lg, ref, a, r = batch()
l, lg_log = new.grpo_v2_loss(**common(lg, ref, a, r), scale_rewards=False)
adv = (r.view(S, G) - r.view(S, G).mean(-1, keepdim=True)).abs().mean()
check("scale_rewards=False -> |A| = |r - mean|", torch.allclose(lg_log["advantage_abs"], adv))
print("FAILURES:", fails); sys.exit(1 if fails else 0)
