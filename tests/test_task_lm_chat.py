"""E2 check: with task_lm_chat=false (the default) the task-LM path is byte-identical
to the original code (commit 51fd5cc): same template strings, same per-row token
budgets, same post-processed outputs. Also exercises the chat path.
Needs the gpt2-xl and Qwen tokenizers in the HF cache, no GPU. From the repo root:
    python tests/test_task_lm_chat.py
"""
import os, sys, types
sys.path.insert(0, ".")
from omegaconf import OmegaConf

fails = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"); (None if ok else fails.append(name))

# deterministic fake backend: records what it was asked, returns fixed raw text
RAW = ['great food and nice staff ." "', 'He was brave too!" and more', ' "Thanks a lot." \n second line',
       'no end punct at all', 'Is it? yes." x', '', 'A. B. C."', 'café — “quoted” ok."']
class FakeLM:
    def __init__(self): self.calls = []
    def generate(self, templates, max_new, num_samples, top_k, top_p):
        self.calls.append((list(templates), list(max_new), num_samples, top_k, top_p))
        return [[RAW[(i + j) % len(RAW)] for j in range(num_samples)] for i in range(len(templates))]

import tst_modules.prompted_generator as newmod
src = open("tests/reference/prompted_generator_51fd5cc.py").read()
src = src.replace("from .task_lm import build_task_lm", "build_task_lm = None")
orig = types.ModuleType("orig_pg"); exec(compile(src, "orig_pg", "exec"), orig.__dict__)

def make(mod, **kw):
    fake = FakeLM()
    mod.build_task_lm = lambda *a, **k: fake
    g = mod.PromptedGenerator("openai-community/gpt2-xl", '{prompt} "{sentence_1}" "', '"',
                              "<|endoftext|>", "cpu", kw.pop("lower", True), kw.pop("ctrl", True), **kw)
    return g, fake

prompts = ["Positive tone", " sentence:", "", "»✓ odd tokens", "Rewrite politely"]
sources = ["the food was cold and the waiter was rude .", "he had steel balls too !",
           "you are a complete idiot , shut up", "Ünïcödé  double  spaces", "x"]
for lower in (True, False):
    for ctrl in (True, False):
        go, fo = make(orig, lower=lower, ctrl=ctrl)
        gn, fn = make(newmod, lower=lower, ctrl=ctrl)
        oo = go.sample_generate_grouped(prompts, sources, 7, 10, 1.0)
        on = gn.sample_generate_grouped(prompts, sources, 7, 10, 1.0)
        tag = f"lower={lower} ctrl={ctrl}"
        check(f"templates identical ({tag})", fo.calls[0][0] == fn.calls[0][0])
        check(f"token budgets identical ({tag})", fo.calls[0][1:] == fn.calls[0][1:])
        check(f"outputs identical ({tag})", oo == on)
        b1 = go.sample_generate_batch("p", sources, 3, 10, 1.0); b2 = gn.sample_generate_batch("p", sources, 3, 10, 1.0)
        check(f"sample_generate_batch identical ({tag})", b1 == b2 and fo.calls[-1] == fn.calls[-1])
        check(f"postprocess identical on every raw ({tag})",
              all(go.postprocess_output(t) == gn.postprocess_output(t) for t in RAW))
print("example template:", repr(fn.calls[0][0][0]))

# config defaults keep the original path
from tst_score import resolve_task_instruction
cfg = OmegaConf.load("tst_config.yaml")
check("config default task_lm_chat is false", cfg.task_lm_chat is False)
check("config default instruction resolves to None", resolve_task_instruction(cfg) is None)
cfg.task_instruction = "paradetox"
inst = resolve_task_instruction(cfg)
check("preset resolves", inst.startswith("Rewrite the following comment") and "\nStyle hint: {prompt}\nComment:" in inst, repr(inst))
cfg.task_instruction = "Literal {prompt} / {sentence_1}"
check("literal instruction passes through", resolve_task_instruction(cfg) == "Literal {prompt} / {sentence_1}")

# chat path
fake = FakeLM(); newmod.build_task_lm = lambda *a, **k: fake
OmegaConf.set_struct(cfg, False); cfg.task_instruction = "paradetox"
gc = newmod.PromptedGenerator("Qwen/Qwen2.5-1.5B-Instruct", "unused", '"', "<|endoftext|>", "cpu", False, True,
                              chat=True, instruction=resolve_task_instruction(cfg))
out = gc.sample_generate_grouped(["be kind"], ["you are a complete idiot , shut up"], 4, 10, 1.0)
t = fake.calls[0][0][0]
check("chat template uses the model's chat format", t.startswith("<|im_start|>") and t.rstrip().endswith("<|im_start|>assistant"), repr(t))
check("chat template carries hint and source", "Style hint: be kind\nComment: \"you are a complete idiot , shut up\"" in t)
from transformers import AutoTokenizer
qtok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
check("chat budget uses the Qwen tokenizer", fake.calls[0][1][0] == max(1, int(__import__("math").ceil(max(1.5 * len(qtok("you are a complete idiot , shut up")["input_ids"]), len(qtok("you are a complete idiot , shut up")["input_ids"]) + 10)))))
cases = {' "Thanks a lot." \n second line': "Thanks a lot.", "\n\nHello there!\nmore": "Hello there!",
         "“Be nice.”": "Be nice.", "plain text": "plain text", "": "", "'Fine.' he said. Then.": "Fine."}
check("chat cut cases", all(gc.postprocess_output(k) == v for k, v in cases.items()),
      str({k: gc.postprocess_output(k) for k in cases}))
try:
    newmod.PromptedGenerator("Qwen/Qwen2.5-1.5B-Instruct", "u", '"', "<|endoftext|>", "cpu", False, True, chat=True)
    check("chat without instruction is rejected", False)
except ValueError:
    check("chat without instruction is rejected", True)
print("chat example:", repr(t)); print("chat outputs:", out[0])
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
