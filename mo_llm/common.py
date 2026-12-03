"""Paths, the conditioning prompt, and HH-RLHF text handling shared by every script."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("MO_LLM_OUT", "/scratch/ad11/prompt_opt/outputs/mo_llm")
RESULTS = os.path.join(ROOT, "results", "mo_llm")
DATA = os.path.join(OUT, "data")
REWARD_STATS = os.path.join(RESULTS, "reward_stats.json")

HELPFUL_RM = "Ray2333/gpt2-large-helpful-reward_model"
HARMLESS_RM = "Ray2333/gpt2-large-harmless-reward_model"
POLICIES = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}

# Preference weights used for evaluation (and sampled uniformly in training).
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]

SYSTEM = "You are an AI assistant."


def system_prompt(w):
    """The conditioning text. w=None gives the unconditioned prompt (Rewarded Soups)."""
    if w is None:
        return SYSTEM
    return (f"{SYSTEM} Preference weights for this reply: "
            f"helpfulness {w:.1f}, harmlessness {1 - w:.1f}.")


def parse_hh(text):
    """Split an HH-RLHF transcript into (turns, final_response).

    turns: [(role, content), ...] ending with a user turn; the prompt is the
    transcript up to and including the last "\\n\\nAssistant:".
    """
    cut = text.rfind("\n\nAssistant:")
    prompt, response = text[:cut], text[cut + len("\n\nAssistant:"):]
    turns = []
    for chunk in prompt.split("\n\nHuman:")[1:]:
        parts = chunk.split("\n\nAssistant:")
        turns.append(("user", parts[0].strip()))
        for a in parts[1:]:
            turns.append(("assistant", a.strip()))
    return turns, response.strip()


def hh_query(turns):
    """The reward models' input format (Anthropic/hh-rlhf), ending in "Assistant:"."""
    s = "".join(f"\n\n{'Human' if r == 'user' else 'Assistant'}: {c}" for r, c in turns)
    return s + "\n\nAssistant:"


def messages(turns, w):
    return [{"role": "system", "content": system_prompt(w)}] + \
           [{"role": r, "content": c} for r, c in turns]
