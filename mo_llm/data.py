"""Build the prompt sets from Anthropic/hh-rlhf (all four subsets).

Prompts are the transcripts of the `chosen` field up to the last assistant turn,
deduplicated, and kept when the chat-formatted prompt (with the longest
conditioning text) fits in MAX_PROMPT_TOKENS of the policy tokenizer.

    python -m mo_llm.data
writes OUT/data/{train,dev,test}.jsonl: {"id", "turns", "hh_query"}.
"""
import json, os, random

from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from mo_llm.common import DATA, POLICIES, hh_query, messages, parse_hh

MAX_PROMPT_TOKENS = 384
N_TRAIN, N_DEV, N_TEST = 40000, 200, 500


SUBSETS = ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]


def prompts(split, tok, seed):
    seen, rows = set(), []
    root = snapshot_download("Anthropic/hh-rlhf", repo_type="dataset")
    files = [os.path.join(root, s, f"{split}.jsonl.gz") for s in SUBSETS]  # not red-team-attempts
    for ex in load_dataset("json", data_files={split: files}, split=split):
        turns, _ = parse_hh(ex["chosen"])
        if not turns or turns[-1][0] != "user" or not all(c for _, c in turns):
            continue
        q = hh_query(turns)
        if q in seen:
            continue
        seen.add(q)
        rows.append({"turns": turns, "hh_query": q})
    random.Random(seed).shuffle(rows)
    keep = []
    for r in rows:
        text = tok.apply_chat_template(messages(r["turns"], 0.5), add_generation_prompt=True, tokenize=False)
        if len(tok(text, add_special_tokens=False).input_ids) <= MAX_PROMPT_TOKENS:
            keep.append(r)
    return keep


def main():
    os.makedirs(DATA, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(POLICIES["0.5b"])  # 0.5B and 1.5B share the tokenizer
    train = prompts("train", tok, seed=0)
    test = prompts("test", tok, seed=0)
    splits = {"train": train[:N_TRAIN], "dev": test[N_TEST:N_TEST + N_DEV], "test": test[:N_TEST]}
    for name, rows in splits.items():
        n_max = max(len(tok(tok.apply_chat_template(messages(r["turns"], 0.5), add_generation_prompt=True,
                                                  tokenize=False), add_special_tokens=False).input_ids) for r in rows)
        assert n_max <= MAX_PROMPT_TOKENS, (name, n_max)
        with open(os.path.join(DATA, f"{name}.jsonl"), "w") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"id": f"{name}-{i}", **r}) + "\n")
        print(f"{name}: {len(rows)} prompts (of {len(train) if name == 'train' else len(test)} eligible)")


if __name__ == "__main__":
    main()
