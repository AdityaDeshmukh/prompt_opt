"""One training run.

    python -m mo_llm.train --algo grpo   --policy 0.5b --mode weighted --lr 1e-6 --steps 300 --run NAME
    python -m mo_llm.train --algo rrebel --policy 0.5b --mode weighted --lr 1e-6 --steps 300 --run NAME
    python -m mo_llm.train --algo grpo   --policy 0.5b --mode helpful  ...   # Rewarded Soups ingredient

GRPO is GRPOConfig() with TRL's defaults; only the settings that every method
shares are set here (group size, prompts per step, completion length, steps,
learning rate, vLLM colocated generation, checkpointing). R-REBEL adds its own
four settings (mo_llm/rrebel_trainer.py).
"""
import argparse, glob, json, os, random, shutil

from datasets import Dataset
from transformers import TrainerCallback

from mo_llm.common import DATA, OUT, POLICIES, WEIGHTS, messages
from mo_llm.rewards import RewardScorer, load_stats, make_reward_func


def build_dataset(mode, seed):
    rows = [json.loads(l) for l in open(os.path.join(DATA, "train.jsonl"))]
    rng = random.Random(seed)
    out = []
    for r in rows:
        if mode == "weighted":
            w = rng.choice(WEIGHTS)
            prompt = messages(r["turns"], w)
        else:  # single objective: unconditioned prompt; w only labels the run
            w = 1.0 if mode == "helpful" else 0.0
            prompt = messages(r["turns"], None)
        out.append({"prompt": prompt, "w": w, "hh_query": r["hh_query"]})
    return Dataset.from_list(out)


def latest_checkpoint(out_dir):
    done = [d for d in glob.glob(os.path.join(out_dir, "checkpoint-*"))
            if os.path.exists(os.path.join(d, "trainer_state.json"))]
    return max(done, key=lambda d: int(d.rsplit("-", 1)[1])) if done else None


class SyncRefOnResume(TrainerCallback):
    """A resumed R-REBEL run gets TRL's freshly built reference (the base model)
    until the next lag boundary. Checkpoints are saved only at multiples of
    rrebel_lag, right after the reference was copied from the policy, so on
    resume the correct reference is the restored policy itself."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step > 0:
            import torch
            policy = self.trainer.accelerator.unwrap_model(self.trainer.model)
            with torch.no_grad():
                self.trainer.ref_model.load_state_dict(policy.state_dict())
            print(f"resumed at step {state.global_step}: reference re-synced to the restored policy")


class JsonlLog(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["grpo", "rrebel"], required=True)
    ap.add_argument("--policy", choices=sorted(POLICIES), default="0.5b")
    ap.add_argument("--mode", choices=["weighted", "helpful", "harmless"], default="weighted")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", required=True)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=32)
    ap.add_argument("--micro", type=int, default=32, help="completions per micro-batch")
    ap.add_argument("--max_completion", type=int, default=256)
    ap.add_argument("--vllm_mem", type=float, default=0.3)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--beta", type=float, default=None,
                    help="GRPO KL coefficient; default: TRL's (0.0, no reference model)")
    ap.add_argument("--rrebel_beta", type=float, default=0.5)
    ap.add_argument("--rrebel_lag", type=int, default=50)
    ap.add_argument("--rrebel_loss", default="huber")
    a = ap.parse_args()

    out_dir = os.path.join(OUT, "runs", a.run)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "final", "model.safetensors")):
        print(f"{a.run}: already finished, skipping training")
        return
    # Full checkpoints (model, optimizer, scheduler, RNG) every save_steps, so a run
    # that hits the 4-hour limit or is preempted resumes where it stopped.
    resume = latest_checkpoint(out_dir)
    if resume is None and os.path.exists(os.path.join(out_dir, "log.jsonl")):
        os.remove(os.path.join(out_dir, "log.jsonl"))  # restarted before its first checkpoint
    if a.algo == "rrebel":
        assert a.save_steps % a.rrebel_lag == 0, "checkpoints must fall on reference copies"
    json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=1)

    completions_per_step = a.prompts_per_step * a.group
    assert completions_per_step % a.micro == 0
    common = dict(
        output_dir=out_dir, learning_rate=a.lr, max_steps=a.steps, seed=a.seed,
        num_generations=a.group, per_device_train_batch_size=a.micro,
        gradient_accumulation_steps=completions_per_step // a.micro,
        max_completion_length=a.max_completion,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
        report_to="none",
    )
    if a.algo == "grpo":
        from trl import GRPOConfig as Config, GRPOTrainer as Trainer
        cfg = Config(**common, **({} if a.beta is None else {"beta": a.beta}))
    else:
        from mo_llm.rrebel_trainer import RRebelConfig as Config, RRebelTrainer as Trainer
        cfg = Config(**common, rrebel_beta=a.rrebel_beta, rrebel_lag=a.rrebel_lag, rrebel_loss=a.rrebel_loss)

    scorer = RewardScorer()
    objective = None if a.mode == "weighted" else a.mode
    reward = make_reward_func(scorer, load_stats(), objective)
    trainer = Trainer(model=POLICIES[a.policy], reward_funcs=[reward], args=cfg,
                      train_dataset=build_dataset(a.mode, a.seed),
                      callbacks=[JsonlLog(os.path.join(out_dir, "log.jsonl"))])
    if a.algo == "rrebel":
        trainer.add_callback(SyncRefOnResume(trainer))
    # Record every setting the run actually used, TRL defaults included.
    json.dump(cfg.to_dict(), open(os.path.join(out_dir, "config.json"), "w"), indent=1, default=str)
    if resume:
        print(f"{a.run}: resuming from {resume}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(os.path.join(out_dir, "final"))
    for d in glob.glob(os.path.join(out_dir, "checkpoint-*")):  # ~15 GB each at 1.5B
        shutil.rmtree(d)


if __name__ == "__main__":
    main()
