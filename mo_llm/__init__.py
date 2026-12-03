"""Direct multi-objective fine-tuning of a language model (helpful vs harmless).

One policy, conditioned on a preference weight w in its system prompt, is
trained on the reward w * helpful + (1 - w) * harmless (each reward model
standardized by fixed constants). GRPO is TRL's GRPOTrainer with its default
settings; R-REBEL is a subclass that replaces only the loss
(mo_llm/rrebel_trainer.py), so generation, batching, reward scoring and the
group standardization are the same code for both. Rewarded Soups trains one
model per objective and interpolates their weights.

    python -m mo_llm.data           # build train/test prompt sets
    python -m mo_llm.calibrate      # reward-model constants + reward-scale probe
    python -m mo_llm.train ...      # one training run
    python -m mo_llm.evaluate ...   # Pareto front of a trained model
"""
