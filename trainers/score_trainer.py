import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Dict, Any, Union, List
import os
import shutil
import wandb
import json
import click

from modules import BaseScoreModule
from modules.score_loss_module import _mem_report, _MEM_DEBUG
from utils import utils
from .trainer_utils import get_default_train_op, set_random_seed
from omegaconf import DictConfig, OmegaConf

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class ScoreTrainer:
    """Trainer that runs for a specified number of epochs. 

    Each epoch can run for a specified number of batches.
    Evaluation is done at the end of each epoch """

    def __init__(
        self,
        module: BaseScoreModule,
        train_dataset: Optional[Dataset],
        eval_dataset: Optional[Dataset],
        config: "DictConfig"
    ):
        assert config.do_eval == False or eval_dataset is not None, \
            "Need to have eval_dataset if do_eval is True"
        self.module = module

        self.train_dataset = train_dataset
        self.train_batch_size = config.train_batch_size
        self.train_shuffle = config.train_shuffle
        self.train_drop_last = config.train_drop_last
        self.num_train_epochs = config.num_train_epochs
        self.max_train_steps = config.max_train_steps

        self.eval_dataset = eval_dataset
        self.do_eval = config.do_eval
        self.eval_batch_size = config.eval_batch_size
        self.eval_steps = config.eval_steps

        self.do_save = config.do_save
        self.save_dir = config.save_dir
        self.save_steps = config.save_steps
        # Off-scratch mirror of the newest checkpoint (see _mirror_checkpoint).
        # None/empty = disabled, so runs that don't set it behave exactly as
        # before.
        self.ckpt_mirror_dir = config.get('ckpt_mirror_dir', None)
        self.saved_steps: int = -1

        self.train_op, self.zero_grad_op = get_default_train_op(
            self.module._model,
            config.learning_rate,
            config.gradient_clip,
            config.gradient_clip_norm)

        if config.checkpoint_path is not None:
            self._load_checkpoint(config.checkpoint_path)

        if config.random_seed is not None:
            set_random_seed(config.random_seed)

        self.report_to_wandb = config.report_to_wandb
        self.project_name = config.project_name
        self.run_name = config.run_name

        self.random_lmbda = config.random_lmbda
        self.eval_lmbdas = config.get('eval_lmbdas', None)

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.module.load_state_dict(checkpoint["model_state_dict"])
        self.saved_steps = checkpoint["steps"]
        print(click.style(f"Loaded module from {checkpoint_path}", fg="green"))

    def _save_checkpoint(self, total_steps: int, ckpt_path: str) -> None:
        # atomic write: a SIGTERM/SIGKILL (timeout, preemption, quota kill)
        # mid-save must never leave a truncated file as the latest
        # checkpoint, or resume would crash and end the chain
        tmp_path = ckpt_path + ".tmp"
        torch.save({"steps": total_steps,
                    "model_state_dict": self.module.state_dict()}, tmp_path)
        os.replace(tmp_path, ckpt_path)
        self._mirror_checkpoint(ckpt_path, total_steps)

    def _mirror_checkpoint(self, ckpt_path: str, total_steps: int) -> None:
        """Keep an off-scratch copy of the newest checkpoint, replaced in place.

        Why this exists: /scratch is purgeable, and the 2026-09 purge destroyed
        every checkpoint of a completed 15-run campaign. Anything a paper
        depends on must also exist somewhere that is not purgeable.

        Why it lives HERE rather than in the SLURM script: this runs on the
        checkpoint-save event itself, so nothing has to poll or watch the
        filesystem, and it fires even if the job is later killed in a way that
        skips the shell's EXIT trap (SIGKILL, node failure, preemption).

        Footprint is bounded BY DESIGN -- exactly one .pth per run, overwritten
        in place -- because unbounded growth in home is what killed the v2
        campaign when it hit the 100G quota. The step number is stored inside
        the checkpoint (key "steps") so a fixed filename loses no information;
        a one-line .step marker is written alongside it so the current step is
        readable without loading ~750MB of tensors.

        Never fatal: a failed mirror (quota, Lustre hiccup, missing dir) warns
        and training continues. Losing the mirror is bad; losing the run is
        worse.
        """
        mirror_dir = getattr(self, "ckpt_mirror_dir", None)
        if not mirror_dir:
            return
        try:
            os.makedirs(mirror_dir, exist_ok=True)
            dst = os.path.join(mirror_dir, "ckpt.latest.pth")
            tmp = dst + ".tmp"
            shutil.copyfile(ckpt_path, tmp)
            os.replace(tmp, dst)          # atomic swap; readers never see a partial file
            with open(os.path.join(mirror_dir, "ckpt.latest.step"), "w") as f:
                f.write(f"{total_steps}\n")
            print(f"mirrored step {total_steps} -> {dst} "
                  f"({os.path.getsize(dst) / 1e6:.0f} MB)", flush=True)
        except Exception as e:
            print(f"WARNING: checkpoint mirror to {mirror_dir} failed "
                  f"({type(e).__name__}: {e}); training continues", flush=True)

    def _get_train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_dataset,
                          shuffle=self.train_shuffle,
                          batch_size=self.train_batch_size,
                          drop_last=self.train_drop_last)

    # @torch.no_grad
    def _train_step(
        self,
        step: int,
        batch: Dict[str, Any]
    ) -> Dict[str, Any]:
        model = self.module.train()
        
        print('----------------------------------------------')
        print("Step:", step)

        n = len(batch['source_texts'])
        model._pre_steps(step)

        if self.random_lmbda:
            lmbda = torch.rand(n).to(device)
        else:
            lmbda = torch.tensor([0.5]).repeat(n).to(device)

        # One rollout, one gradient step for every algorithm (the previous
        # retry-until-loss<1000 loop re-rolled up to 10x, accumulating the
        # rejected gradients without zero_grad, and let NaN losses through).
        loss, batch_log = model(lmbda, batch)
        if not torch.isfinite(loss):
            print(f"WARNING: non-finite loss at step {step}; skipping update")
            self.zero_grad_op()
            batch_log['skipped_step'] = 1.0
            return batch_log
        loss.backward()
        self.train_op()
        # grpo_updates > 1: further clipped steps on the SAME rollout (PPO/verl/
        # DAPO-style); every other algorithm keeps exactly one step per rollout
        for k in range(getattr(model, 'extra_updates', 0)):
            loss_k, log_k = model.extra_update()
            if not torch.isfinite(loss_k):
                print(f"WARNING: non-finite loss in extra update {k + 1} at step {step}")
                self.zero_grad_op()
                break
            loss_k.backward()
            self.train_op()
            if 'loss/clip_frac' not in batch_log and 'clip_frac' in log_k:
                batch_log['loss/clip_frac_last'] = log_k['clip_frac']
        if getattr(model, '_rollout', None) is not None:
            model._rollout = None
        _mem_report("after backward + optimizer step")
        if _MEM_DEBUG and torch.cuda.is_available():
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)

        return batch_log

    def train(self,
              report_to_wandb: Optional[bool] = None,
              project_name: Optional[str] = None,
              run_name: Optional[str] = None,
              config: Optional["DictConfig"] = None) -> None:
        # Configure Wandb reporting
        if report_to_wandb is None:
            report_to_wandb = self.report_to_wandb
        if project_name is None:
            project_name = self.project_name
        if run_name is None: 
            run_name = self.run_name
        if config is not None:
            config = OmegaConf.to_container(config, resolve=True)
        if report_to_wandb:
            # deterministic id + resume so SLURM requeues continue the same
            # wandb series instead of creating duplicate runs. Wrapped so a
            # wandb outage/slow node can NEVER kill a training cycle (that
            # would also burn the no-progress retry budget); we just train
            # this cycle without logging and try again next resubmit.
            try:
                wandb.init(project=project_name, name=run_name, config=config,
                           id=run_name, resume='allow' if run_name else None,
                           settings=wandb.Settings(init_timeout=300))
                # Keep wandb's native _step as the x-axis: it is present on
                # every row and monotonic across resubmits, so plots form one
                # continuous line. (A custom step_metric fragments the plot,
                # because history from cycles before the metric existed has no
                # such field.) This explicit reset also un-sticks any prior
                # step_metric on resumed runs.
                wandb.define_metric("*", step_metric="_step")
                wandb.watch(self.module, log=None)
            except Exception as e:
                print(f"WARNING: wandb.init failed ({type(e).__name__}: {e}); "
                      f"training this cycle WITHOUT wandb logging", flush=True)
                report_to_wandb = False

        # Create saving path
        eval_save_dir = os.path.join(self.save_dir, "eval")
        ckpt_save_dir = os.path.join(self.save_dir, "ckpt")
        if not os.path.exists(eval_save_dir):
            os.makedirs(eval_save_dir)
        if not os.path.exists(ckpt_save_dir):
            os.makedirs(ckpt_save_dir)

        train_dataloader = self._get_train_dataloader()
        # Determine whether to train by epoch or steps
        if self.max_train_steps < 0:
            total_train_epochs = self.num_train_epochs
        else:
            num_batches_per_epoch = len(train_dataloader)
            total_train_epochs = \
                (self.max_train_steps // num_batches_per_epoch
                 + int(self.max_train_steps % num_batches_per_epoch > 0))

        # Determine whether to evaluate by epoch or steps
        eval_by_steps = self.eval_steps > 0
        # Determine whether to save by epoch or steps
        save_by_steps = self.save_steps > 0

        print(f"Length of train dataloader: {len(train_dataloader)}")
        # global_step counts batches across epochs so that checkpoint resume
        # (saved_steps = total steps) works past the first epoch
        global_step = 0
        total_steps = max(0, self.saved_steps)
        for epoch in range(total_train_epochs):
            for batch in train_dataloader:
                global_step += 1
                if global_step > self.saved_steps:
                    batch_log = self._train_step(global_step, batch)
                    if report_to_wandb:
                        wandb.log(batch_log)
                    total_steps = global_step

                    if self.do_eval and eval_by_steps \
                            and total_steps % self.eval_steps == 0:
                        output_save_path = \
                            os.path.join(eval_save_dir,
                                        f'outputs.step.{total_steps}.json')
                        with torch.no_grad():
                            eval_log = self.evaluate(output_save_path=output_save_path)
                        if report_to_wandb:
                            wandb.log(eval_log)

                    if self.do_save and save_by_steps \
                            and total_steps % self.save_steps == 0:
                        self._save_checkpoint(
                            total_steps,
                            os.path.join(ckpt_save_dir,
                                         f"ckpt.step.{total_steps}.pth"))

                    if total_steps == self.max_train_steps:
                        break

            if self.do_eval and not eval_by_steps:
                print('Saving...........')
                output_save_path = os.path.join(eval_save_dir,
                                                f'outputs.epoch.{epoch+1}.json')
                eval_log = self.evaluate(output_save_path=output_save_path)
                if report_to_wandb:
                    wandb.log(eval_log)

            if self.do_save and not save_by_steps:
                self._save_checkpoint(
                    total_steps,
                    os.path.join(ckpt_save_dir, f"ckpt.epoch.{epoch+1}.pth"))

    def _get_eval_dataloader(self, eval_dataset: Dataset) -> DataLoader:
        return DataLoader(eval_dataset,
                          batch_size=self.eval_batch_size, drop_last=False)

    def evaluate(
        self,
        lmbda: torch.Tensor = torch.tensor(-1),
        eval_dataset: Optional[Dataset] = None,
        output_save_path: Optional[str] = None
    ) -> Dict[str, np.number]:
        if eval_dataset is None:
            eval_dataset = self.eval_dataset
        eval_dataloader = self._get_eval_dataloader(eval_dataset)
        if lmbda == -1:
            # `eval_lmbdas` (config) overrides the default 10-point grid; the
            # default is unchanged so train-time evals stay comparable.
            grid = getattr(self, 'eval_lmbdas', None)
            lmbdas = (torch.tensor([float(v) for v in grid])
                      if grid else torch.arange(0, 1, 0.1))
        else:
            lmbdas = [lmbda]
        model = self.module.eval()
        hypos = []
        mean_scores = []
        mean_contents= []
        mean_styles = []
        json_lmbdas = []
        rows = {'src': [], 'lmbda': [], 'score': [], 'content': [],
                'style': [], 'feasible': []}
        n_seen = 0
        print('------------------------------Start Eval--------------------------------')
        for batch in eval_dataloader:
            n_batch = len(batch['source_texts'])
            for lmbda in lmbdas:
                infer_outputs: Dict[str, Union[torch.Tensor, List[List[str]]]]
                lmbda = lmbda.repeat_interleave(len(batch['source_texts'])).to(device)
                infer_outputs = model.infer(lmbda,batch)
                hypos += infer_outputs['sample_tokens']

                scores_tensor, content_tensor, style_tensor, score_log = model.compute_scores(
                    lmbda=lmbda,
                    batch=batch,
                    output_tokens=infer_outputs['sample_tokens'])
                mean_scores.append(score_log['mean_score'].tolist())
                mean_contents.append(score_log['mean_content'].tolist())
                mean_styles.append(score_log['mean_style'].tolist())
                json_lmbdas.append(lmbda.tolist()[0])
                per_row = getattr(self.module._score, 'last_infer_rows', None)
                if per_row is not None:
                    rows['src'] += list(range(n_seen, n_seen + n_batch))
                    rows['lmbda'] += [json_lmbdas[-1]] * n_batch
                    for key in ('score', 'content', 'style', 'feasible'):
                        rows[key] += per_row[key].tolist()
            n_seen += n_batch
        if output_save_path is not None:
            out = {'output_tokens': hypos,
                   'lmbdas': json_lmbdas,
                   'mean_scores': mean_scores,
                   'mean_contents': mean_contents,
                   'mean_styles': mean_styles}
            if rows['src']:
                out['rows'] = rows   # per-(sentence, lambda); added 2026-09-26
            json.dump(out, open(output_save_path, 'w'))
        
        mean_score = torch.Tensor(mean_scores).mean(dim=-1).mean().item()
        mean_content = torch.Tensor(mean_contents).mean(dim=-1).mean().item()
        mean_style = torch.Tensor(mean_styles).mean(dim=-1).mean().item()

        score_log = {
            "mean_score": mean_score,
            "mean_content": mean_content,
            "mean_style": mean_style
        }

        utils.add_prefix_to_dict_keys_inplace(
            score_log,
            prefix=f"eval/scores/")

        print('Finish Eval')
        return utils.unionize_dicts([
            score_log,
            # gem_scores_dict,
            {
                f"eval/output_length": np.mean([len(tokens) \
                                                for tokens in hypos])
            }
        ])