"""Controlled test of "R-REBEL helps when rewards are dense": a contextual
bandit with a tabular softmax policy, trained with the repository's own losses
(_rrebel_core, grpo_v2_loss), under reward models that differ only in how much
information each reward carries.

Task: S contexts x V actions, true quality q(c, a) ~ N(0, 1). The policy samples
G actions per context (a group), observes rewards, takes ONE Adam step per batch
(as in our pipeline). R-REBEL refreshes its reference every K steps; GRPO anchors
to the initial (uniform) policy.

Reward models (the "density dial"):
  bernN  : r = (1/N) * #passes in N trials, pass prob p = sigmoid(3 (q - q_90%)):
           N=1 is pure pass/fail (sparse); larger N is a graded pass RATE, the
           Monte-Carlo-averaged reward of our text pipeline.
  gauss  : r = q + 0.5 eps,          eps ~ N(0,1)       (continuous, light tails)
  heavy  : r = q + 0.5 eps,          eps ~ Student-t(1.5) (continuous, heavy tails)
Metric: normalized true quality of the final policy, (E_pi q - mean q) / (max q - mean q),
averaged over contexts (1 = always the best action); best learning rate per method.

    python analysis/density_sim.py [--quick]   -> results/density_sim.json, paper/figures/density_sim.pdf
"""
import argparse, itertools, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS = ["bern1", "bern4", "bern16", "bern64", "gauss", "heavy"]
METHODS = ["grpo", "grpo_kl_ent", "rebel_l2_std", "rrebel_l1_std", "rrebel_huber_std"]
LRS = [0.01, 0.03, 0.1, 0.3, 1.0]


def observe(q, p, ctx, acts, obs, g):
    qa, pa = q[ctx].gather(1, acts), p[ctx].gather(1, acts)
    if obs.startswith("bern"):
        n = int(obs[4:])
        return torch.binomial(torch.full_like(pa, float(n)), pa, generator=g) / n
    if obs == "gauss":
        return qa + 0.5 * torch.randn(qa.shape, generator=g)
    if obs == "heavy":
        u = torch.randn(qa.shape, generator=g); v = torch.distributions.Chi2(1.5).sample(qa.shape)
        return qa + 0.5 * u / torch.sqrt(v / 1.5)        # Student-t(1.5); Chi2 uses the global RNG (seeded)
    raise ValueError(obs)


def run(args):
    method, obs, lr, seed, S, V, B, G, T, K = args
    label = method                          # results are grouped by the label
    if "@K" in method:                      # e.g. rrebel_huber_std@K5
        method, K = method.split("@K")[0], int(method.split("@K")[1])
    import losses.loss_functions as lf
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(S, V, generator=g)
    p = torch.sigmoid(3 * (q - q.quantile(0.9, dim=1, keepdim=True)))
    qn = lambda th: ((F.softmax(th, -1) * q).sum(1) - q.mean(1)) / (q.max(1).values - q.mean(1))
    theta = torch.zeros(S, V, requires_grad=True)
    anchor = torch.zeros(S, V)
    ref = theta.detach().clone()
    opt = torch.optim.Adam([theta], lr=lr)
    lam = torch.zeros(B)
    curve = []
    for t in range(T):
        if (method.startswith("r") or method.startswith("grpo_klreset")) and t % K == 0:
            ref = theta.detach().clone()                          # lagged reference
        ctx = torch.randint(0, S, (B,), generator=g)
        logits = theta[ctx]
        with torch.no_grad():
            acts = torch.multinomial(F.softmax(logits, -1), G, replacement=True, generator=g)
        r = observe(q, p, ctx, acts, obs, g)
        L = logits.repeat_interleave(G, 0).unsqueeze(1)
        A = acts.reshape(-1, 1)
        if method == "grpo":
            loss, _ = lf.grpo_v2_loss(lmbda=lam, logits=L, logits_=L.detach(), actions=A, scores_tensor=r.reshape(-1),
                                      content_tensor=None, style_tensor=None, num_src=B, beta=0.0)
        elif method == "grpo_kl_ent":
            L_ = anchor[ctx].repeat_interleave(G, 0).unsqueeze(1)
            loss, _ = lf.grpo_v2_loss(lmbda=lam, logits=L, logits_=L_, actions=A, scores_tensor=r.reshape(-1),
                                      content_tensor=None, style_tensor=None, num_src=B, beta=0.04, ent_coef=0.01)
        elif method.startswith("grpo_klreset"):
            # GRPO whose KL anchor is RE-SET to the current policy every K steps
            # (the lag without the regression); KL weight from the name, e.g. grpo_klreset_b0.5
            bkl = float(method.split("_b")[1])
            L_ = ref[ctx].repeat_interleave(G, 0).unsqueeze(1)
            loss, _ = lf.grpo_v2_loss(lmbda=lam, logits=L, logits_=L_, actions=A, scores_tensor=r.reshape(-1),
                                      content_tensor=None, style_tensor=None, num_src=B, beta=bkl)
        elif method == "rrebel_l1_std_tiemask":
            # diagnostic variant (not in the repo losses): l1-std regression that
            # drops pairs with EQUAL rewards. Binary rewards make most pairs ties,
            # and l1's constant-magnitude gradient on their zero targets is noise.
            L_ = ref[ctx].repeat_interleave(G, 0).unsqueeze(1)
            h = 0.5 * lf.get_log_prob_diff(logits=L, logits_=L_, actions=A).view(B, G)
            sc = r / (r.std(-1, keepdim=True) + lf.STD_EPS)
            iu = torch.triu_indices(G, G, 1)
            dh, ds = h[:, iu[0]] - h[:, iu[1]], sc[:, iu[0]] - sc[:, iu[1]]
            keep = (r[:, iu[0]] != r[:, iu[1]]).float()
            loss = ((dh - ds).abs() * keep).sum() / keep.sum().clamp(min=1)
        else:
            d = {"rebel_l2_std": "l2", "rrebel_l1_std": "l1", "rrebel_huber_std": "huber"}[method]
            L_ = ref[ctx].repeat_interleave(G, 0).unsqueeze(1)
            loss, _ = lf._rrebel_core(lmbda=lam, logits=L, logits_=L_, actions=A, scores_tensor=r.reshape(-1),
                                      num_src=B, d_kind=d, beta=0.5, score_scale=0.1, reward_std_scale=True,
                                      ent_coef=0.0, huber_delta=1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if (t + 1) % (T // 20) == 0:
            with torch.no_grad():
                curve.append(float(qn(theta).mean()))
    with torch.no_grad():
        ent = float(-(F.softmax(theta, -1) * F.log_softmax(theta, -1)).sum(1).mean())
    return dict(method=label, obs=obs, lr=lr, seed=seed, final=float(np.mean(curve[-3:])),
                auc=float(np.mean(curve)), curve=curve, entropy=ent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tiemask", action="store_true", help="l1-std with tied pairs dropped, vs l1/Huber/GRPO")
    ap.add_argument("--resetkl", action="store_true", help="GRPO with a KL anchor reset every K steps (lag without regression)")
    ap.add_argument("--lagsweep", action="store_true",
                    help="R-REBEL with reference lag K in {1,5,20,100} (K=1 l2-std == KL-free GRPO)")
    a = ap.parse_args()
    S, V, B, G, T, K = (32, 100, 16, 16, 300, 20) if a.quick else (64, 200, 16, 16, 800, 20)
    seeds = [0, 1] if a.quick else [0, 1, 2, 3]
    global METHODS, OBS
    if a.resetkl:
        METHODS = ["grpo_kl_ent"] + [f"grpo_klreset_b{b}@K{k}" for b in ("0.04", "0.5") for k in (20, 100)] \
                  + ["rebel_l2_std@K100", "rrebel_huber_std@K100"]
        OBS = ["bern1", "bern64", "heavy"]
    if a.tiemask:
        METHODS = ["grpo_kl_ent", "rrebel_l1_std", "rrebel_l1_std_tiemask", "rrebel_huber_std"]
        OBS = ["bern1", "bern4", "bern64", "gauss"]
    if a.lagsweep:
        METHODS = ["grpo"] + [f"{m}@K{k}" for m in ("rebel_l2_std", "rrebel_huber_std", "rrebel_l1_std") for k in (1, 5, 20, 100)]
        OBS = ["bern1", "bern64", "heavy"]
    jobs = [(m, o, lr, s, S, V, B, G, T, K) for m, o, lr, s in itertools.product(METHODS, OBS, LRS, seeds)]
    with Pool(a.procs) as pool:
        res = pool.map(run, jobs, chunksize=4)
    # best learning rate per (method, obs) by mean final quality over seeds
    best = {}
    for m, o in itertools.product(METHODS, OBS):
        by_lr = {lr: [r for r in res if r["method"] == m and r["obs"] == o and r["lr"] == lr] for lr in LRS}
        lr = max(by_lr, key=lambda l: np.mean([r["final"] for r in by_lr[l]]))
        rs = by_lr[lr]
        best[f"{m}|{o}"] = dict(lr=lr, final=float(np.mean([r["final"] for r in rs])), final_sd=float(np.std([r["final"] for r in rs])),
                                auc=float(np.mean([r["auc"] for r in rs])), entropy=float(np.mean([r["entropy"] for r in rs])),
                                curve=np.mean([r["curve"] for r in rs], 0).tolist())
    out = dict(config=dict(S=S, V=V, B=B, G=G, T=T, K=K, seeds=seeds, lrs=LRS), best=best)
    path = os.path.join(ROOT, "results", "density_sim" + ("_lag" if a.lagsweep else "") + ("_tiemask" if a.tiemask else "") + ("_resetkl" if a.resetkl else "") + ("_quick" if a.quick else "") + ".json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{'obs':8s} " + " ".join(f"{m[:18]:>18s}" for m in METHODS))
    for o in OBS:
        print(f"{o:8s} " + " ".join(f"{best[f'{m}|{o}']['final']:.3f}±{best[f'{m}|{o}']['final_sd']:.3f}(lr{best[f'{m}|{o}']['lr']:g})".rjust(18) for m in METHODS))
    print("\nAUC (sample efficiency):")
    for o in OBS:
        print(f"{o:8s} " + " ".join(f"{best[f'{m}|{o}']['auc']:.3f}".rjust(18) for m in METHODS))
    print("\nfinal policy entropy (nats; uniform = %.2f):" % np.log(V))
    for o in OBS:
        print(f"{o:8s} " + " ".join(f"{best[f'{m}|{o}']['entropy']:.2f}".rjust(18) for m in METHODS))
    print("wrote", path)


if __name__ == "__main__":
    main()
