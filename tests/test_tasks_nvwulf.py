"""slurm/nvwulf/tasks_nvwulf.sh: the v6 tasks give exactly the strings that
slurm/tasks.sh gives (so E3 resubmits and evals are unchanged), and the E4 task
summ_cnndm composes into a valid hydra config with the training and eval
command lines of train_nvwulf.slurm / eval_full_nvwulf.slurm for every E4 arm.

  python tests/test_tasks_nvwulf.py      (from the repo root, on NVwulf)
"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
FAILS = []


def check(name, ok, info=""):
    print(("[PASS] " if ok else "[FAIL] ") + name + (" " + info if info and not ok else ""))
    if not ok:
        FAILS.append(name)


def bash(script):
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "NV_REPO": ROOT})
    return r.returncode, r.stdout.strip(), r.stderr.strip()


ORIG = "source slurm/tasks.sh; task_args {}"
NEW = "source slurm/nvwulf/tasks_nvwulf.sh; task_args {}"
for t in ("paradetox", "formality", "shakespeare_xu"):
    a, b = bash(ORIG.format(t)), bash(NEW.format(t))
    check(f"v6 task '{t}' unchanged", a == b and a[0] == 0 and a[1], f"{a} vs {b}")
a, b = bash(ORIG.format("nosuchtask")), bash(NEW.format("nosuchtask"))
check("unknown task still fails", a[0] == 1 and b[0] == 1 and a[2] == b[2], f"{a} vs {b}")
for f in ("slurm/nvwulf/train_nvwulf.slurm", "slurm/nvwulf/eval_full_nvwulf.slurm", "slurm/nvwulf/e4_empty_hint.slurm"):
    src = open(f).read()
    check(f"{f} sources tasks_nvwulf.sh", 'slurm/nvwulf/tasks_nvwulf.sh' in src and 'source "$NV_REPO/slurm/tasks.sh"' not in src)
    check(f"{f} bash syntax", bash(f"bash -n {f}")[0] == 0)

rc, summ, _ = bash(NEW.format("summ_cnndm"))
check("summ_cnndm task args", rc == 0 and "task_type=summarization" in summ and "summ_l_max=50" in summ
      and "summ_quality_scale=2" in summ, summ)

from hydra import compose, initialize_config_dir
from omegaconf import open_dict
with initialize_config_dir(config_dir=ROOT, version_base=None):
    for arm in ("rrebel_huber_std", "grpo_baseref", "grpo_ent"):
        rc, line, _ = bash(f"source slurm/grpo_arms.sh; arm_args {arm}")
        algo, *algo_args = line.split()
        train = (f"algo={algo} random_seed=0 device=cuda:0 device_scorer=cuda:0 task_lm_backend=vllm "
                 f"eval_steps=500 save_steps=150 run_name=x save_dir=/tmp/x ckpt_mirror_dir=/tmp/y "
                 f"reward_constraint=expectation constraint_kappa=5.0 eval_decode=sample "
                 f"report_to_wandb=false max_train_steps=3000 {summ} {' '.join(algo_args)} num_samples=16").split()
        try:
            c = compose(config_name="tst_config", overrides=train)
            ok = (c.task_type == "summarization" and c.dataset == "summ_cnndm" and c.summ_l_max == 50
                  and c.summ_quality_scale == 2 and c.summ_max_new_tokens == 256 and c.num_samples == 16
                  and c.task_lm == "Qwen/Qwen2.5-1.5B-Instruct" and c.task_lm_chat is True
                  and c.task_instruction == "summ" and c.lower_outputs is False and c.algo == algo)
            check(f"train command composes ({arm})", ok)
        except Exception as e:
            check(f"train command composes ({arm})", False, repr(e))
        grid = "[0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]"
        ev = (f"algo={algo} {' '.join(algo_args)} random_seed=0 report_to_wandb=false eval_decode=sample "
              f"reward_constraint=expectation constraint_kappa=5.0 {summ} device=cuda:0 device_scorer=cuda:0 "
              f"task_lm_backend=vllm vllm_seed=0 scorer_dtype=float32").split() + \
             [f"eval_lmbdas={grid}", "eval_subdir=test_full", "save_dir=/tmp/x", "checkpoint_path=/tmp/x.pth"]
        try:
            c = compose(config_name="tst_config", overrides=ev)
            check(f"eval command composes ({arm})", c.task_type == "summarization" and c.num_samples == 50
                  and len(c.eval_lmbdas) == 20)
        except Exception as e:
            check(f"eval command composes ({arm})", False, repr(e))

    # data and wiring with the composed config (needs data/summ_cnndm, i.e. NVwulf)
    if os.path.exists(os.path.join(ROOT, "data", "summ_cnndm", "test.jsonl")):
        from tst_helpers import make_text_style_transfer_datasets, get_style_classifier
        c = compose(config_name="tst_config", overrides=summ.split() + ["max_size=5"])
        tr, dv, te = make_text_style_transfer_datasets(c)
        check("summ_cnndm loads (train/dev/test with max_size=5)",
              len(tr) == 5 and len(dv) == 5 and len(te) == 5 and len(te.target_labels[0].split()) >= 3)
        check("no style classifier for summarization", get_style_classifier("train", c) is None)
        c = compose(config_name="tst_config", overrides=summ.split())
        _, dv, te = make_text_style_transfer_datasets(c)
        check("summ_cnndm full sizes: dev 10, test 500", len(dv) == 10 and len(te) == 500, f"{len(dv)} {len(te)}")
    else:
        print("[SKIP] data/summ_cnndm not present here")

# ---------- personal settings live only in the git-ignored env.local.sh ----------
import glob, re, tempfile
NVDIR = "slurm/nvwulf"
scripts = sorted(glob.glob(f"{NVDIR}/*.slurm") + glob.glob(f"{NVDIR}/*.sh"))
for f in scripts:
    check(f"{f} bash syntax", bash(f"bash -n {f}")[0] == 0)
    if f.endswith(("env.example.sh", "env.local.sh")):   # the template, and the personal file itself
        continue
    src = open(f).read()
    check(f"{f} hard-codes no account, scratch path or home checkout",
          not re.search(r"pn_[a-z]+\d|/lustre/|/scratch/[a-z0-9]+/|\$HOME/rrebel", src))
# (read .gitignore itself: the cluster copy of the repo has no .git)
check("env.local.sh is git-ignored",
      f"{NVDIR}/env.local.sh" in [l.strip() for l in open(".gitignore")])
ex = open(f"{NVDIR}/env.example.sh").read()
check("env.example.sh holds placeholders only",
      all(f'export {k}="<' in ex for k in ("NV_NETID", "NV_ACCOUNT")) and "pn_" not in ex)

clean = {k: v for k, v in os.environ.items() if not k.startswith(("NV_", "SLURM_"))}
with tempfile.TemporaryDirectory() as tmp:
    common = os.path.join(ROOT, NVDIR, "common.sh")
    # without env.local.sh, common.sh stops with a pointer to the template
    r = subprocess.run(["bash", "-c", f'source "{common}"; echo reached'], capture_output=True, text=True,
                       env={**clean, "NV_REPO": tmp})
    check("common.sh refuses to run without env.local.sh",
          r.returncode != 0 and "reached" not in r.stdout and "env.example.sh" in r.stderr, r.stderr)
    # with one, it reads the account and the scratch path from it and exports them
    os.makedirs(os.path.join(tmp, NVDIR))
    with open(os.path.join(tmp, NVDIR, "env.local.sh"), "w") as fh:
        fh.write(f'export NV_ACCOUNT="acct_test"\nexport NV_SCRATCH="{tmp}/scratch"\n')
    r = subprocess.run(["bash", "-c", f'source "{common}"; bash -c \'echo "$NV_ACCOUNT|$NV_SCRATCH|$NV_REPO"\'; echo "$PY|$NV_LOGS"'],
                       capture_output=True, text=True, env={**clean, "NV_REPO": tmp})
    want = f"acct_test|{tmp}/scratch|{tmp}\n{tmp}/scratch/envs/rrebel/bin/python|{tmp}/scratch/logs"
    check("common.sh reads and exports env.local.sh", r.returncode == 0 and r.stdout.strip() == want,
          repr(r.stdout) + r.stderr)

print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
