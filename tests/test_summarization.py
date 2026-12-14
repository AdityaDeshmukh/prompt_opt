"""E4 check: task_type=summarization is off by default and, when off, every path is
the original one; when on, references reach the scorer and the scores are right.
Needs the distilgpt2 / gpt2-xl / Qwen2.5-1.5B tokenizers in the HF cache and
data/paradetox; no GPU (models are stubbed). From the repo root:
    python tests/test_summarization.py
(tests/test_task_lm_chat.py covers the byte-identity of PromptedGenerator's
default path against the original module.)
"""
import json, os, sys, tempfile, types
sys.path.insert(0, ".")
import torch
from omegaconf import OmegaConf, open_dict

fails = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"); (None if ok else fails.append(name))

import tst_score, tst_helpers
import tst_modules.prompted_generator as pgmod
from tst_data_utils import load_text_style_transfer_dataset
from tst_modules.summarization import (SummarizationObjectives, word_count, brevity_score,
                                       rouge_l_f1)

base = OmegaConf.load("tst_config.yaml")
OmegaConf.set_struct(base, False)
check("default task_type is tst", base.task_type == "tst")

# ---------- default path: data, classifier, score-module wiring ----------
para = base.copy()
para.merge_with(OmegaConf.create(dict(dataset="paradetox", style_classifier_path="s-nlp/roberta_toxicity_classifier",
                                      style_tokenizer=None, style_target_label="neutral", lower_outputs=False,
                                      algo="rrebel_huber_std")))
tr, dv, te = tst_helpers.make_text_style_transfer_datasets(para)
src, _ = load_text_style_transfer_dataset("paradetox", 0, "test", None, "./data", None, None, None)
check("default datasets = original loader (paradetox test)",
      te.source_texts == src and te.target_labels == ["neutral"] * len(src), f"n={len(src)}")
check("default classifier lookup unchanged",
      tst_helpers.get_style_classifier("train", para) == "s-nlp/roberta_toxicity_classifier")

rec = {}
class FakeGen:
    def __init__(self, *a, **k): rec["gen"] = (a, k)
class FakeTST:
    def __init__(self, *a, **k): rec["obj"] = ("tst", a, k)
class FakeSumm:
    def __init__(self, *a, **k): rec["obj"] = ("summ", a, k)
real = (tst_score.PromptedGenerator, tst_score.TextStyleTransferObjectives, tst_score.SummarizationObjectives)
tst_score.PromptedGenerator, tst_score.TextStyleTransferObjectives, tst_score.SummarizationObjectives = \
    FakeGen, FakeTST, FakeSumm
para.style_classifier = tst_helpers.get_style_classifier("train", para)
para.device_scorer = "cpu"
tst_score.PromptedTextStyleTransferScore(para)
a, k = rec["gen"]
check("default: generator gets sentence_cut=True, no fixed budget",
      k.get("sentence_cut") is True and k.get("max_new_tokens") is None, str(k))
check("default: generator args otherwise as before",
      a[:2] == ("openai-community/gpt2-xl", '{prompt} "{sentence_1}" "') and k["chat"] is False and k["instruction"] is None)
check("default: style objectives with the classifier",
      rec["obj"][0] == "tst" and rec["obj"][1][:3] == ("s-nlp/roberta_toxicity_classifier",
                                                         "s-nlp/roberta_toxicity_classifier", 256))

# ---------- summarization: data + wiring ----------
tmp = tempfile.mkdtemp()
os.makedirs(os.path.join(tmp, "summ_toy"))
toy = [{"article": f"Article number {i}. It has two sentences.", "summary": f"Summary {i}."} for i in range(7)]
for split in ("train", "dev", "test"):
    with open(os.path.join(tmp, "summ_toy", f"{split}.jsonl"), "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in toy) + "\n\n")
sm = base.copy()
sm.merge_with(OmegaConf.create(dict(task_type="summarization", dataset="summ_toy", base_path=tmp, max_size=5,
                                    summ_l_max=60, task_lm="Qwen/Qwen2.5-1.5B-Instruct", task_lm_chat=True,
                                    task_instruction="summ", lower_outputs=False, algo="rrebel_huber_std",
                                    device_scorer="cpu")))
tr, dv, te = tst_helpers.make_text_style_transfer_datasets(sm)
check("summ loader: articles and references, max_size applied",
      te.source_texts == [r["article"] for r in toy[:5]] and te.target_labels == [r["summary"] for r in toy[:5]])
check("summ: no style classifier", tst_helpers.get_style_classifier("train", sm) is None)
sm.style_classifier = None
tst_score.PromptedTextStyleTransferScore(sm)
a, k = rec["gen"]
check("summ: generator gets sentence_cut=False and the fixed budget",
      k["sentence_cut"] is False and k["max_new_tokens"] == 256 and k["chat"] is True
      and k["instruction"].startswith("Summarize the following article. Output only the summary.\nStyle hint: {prompt}\nArticle:"))
check("summ: summarization objectives with L_max", rec["obj"][0] == "summ" and rec["obj"][1][0] == 60, str(rec["obj"]))
tst_score.PromptedGenerator, tst_score.TextStyleTransferObjectives, tst_score.SummarizationObjectives = real

# ---------- generator in summarization mode ----------
class FakeLM:
    def __init__(self, raw): self.raw, self.calls = raw, []
    def generate(self, templates, max_new, num_samples, top_k, top_p):
        self.calls.append((list(templates), list(max_new)))
        return [[self.raw[(i + j) % len(self.raw)] for j in range(num_samples)] for i in range(len(templates))]
RAW = ['"The council approved the budget. Taxes rise 3%."', "Short one!\n\nSecond paragraph here.",
       "  Plain summary? With a question.  ", ""]
fake = FakeLM(RAW); pgmod.build_task_lm = lambda *a, **k: fake
g = pgmod.PromptedGenerator("Qwen/Qwen2.5-1.5B-Instruct", "unused", '"', "<|endoftext|>", "cpu", False, True,
                            chat=True, instruction=sm.task_instruction_presets["summ"],
                            sentence_cut=False, max_new_tokens=150)
out = g.sample_generate_grouped(["brief", ""], ["A long article. " * 50, "x"], 4, 10, 1.0)
check("summ generator: fixed budget for every row", fake.calls[0][1] == [150, 150])
check("summ generator: hint and article in the chat prompt",
      "Style hint: brief\nArticle: \"A long article." in fake.calls[0][0][0] and fake.calls[0][0][0].startswith("<|im_start|>"))
exp = ["The council approved the budget. Taxes rise 3%.", "Short one!", "Plain summary? With a question.", ""]
check("summ postprocess: first line, quotes stripped, NO sentence cut",
      [g.postprocess_output(r) for r in RAW] == exp, str([g.postprocess_output(r) for r in RAW]))
HDR = ["Summary:\nRetailers must hide cigarettes. Fines apply.",
       "Here's a detailed summary of the article in about 100 words:\n\nSkyscanner grew.",
       "### Summary\nA man died.", "**Summary:**\n\n\"Quoted line.\"\nNote: extra",
       "**Summary:** Police arrested two men.", "Summary of the Article: A man died. More.",
       "Summary:", "Title Without Colon\nBody text.", "Council approves plan: taxes rise.\nMore."]
exp_h = ["Retailers must hide cigarettes. Fines apply.", "Skyscanner grew.", "A man died.", "Quoted line.",
         "Police arrested two men.", "A man died. More.", "", "Title Without Colon",
         "Council approves plan: taxes rise."]
got_h = [g.postprocess_output(r) for r in HDR]
check("summ postprocess: header lines and inline 'Summary:' labels skipped", got_h == exp_h, str(got_h))
gd = pgmod.PromptedGenerator("Qwen/Qwen2.5-1.5B-Instruct", "unused", '"', "<|endoftext|>", "cpu", False, True,
                             chat=True, instruction=sm.task_instruction_presets["summ"])
check("default chat generator still cuts after the first sentence",
      gd.postprocess_output(RAW[0]) == "The council approved the budget.")
check("default chat generator keeps the plain first-line rule (no header skip)",
      gd.postprocess_output("Summary:\nRetailers must hide cigarettes.") == "Summary:")

# ---------- scores ----------
check("word_count", [word_count(t) for t in ["", "  ", "a b  c", "one-word."]] == [0, 0, 3, 1])
check("brevity", [brevity_score(w, 60) for w in (0, 30, 60, 90)] == [100.0, 50.0, 0.0, 0.0])
check("rouge-L identical / disjoint / empty",
      abs(rouge_l_f1("The cat sat.", "the cat sat") - 100) < 1e-9 and rouge_l_f1("dog", "cat") == 0
      and rouge_l_f1("", "cat") == 0)
# LCS("police kill the gunman", "police killed the gunman") = 3: P = R = 3/4
check("rouge-L hand case", abs(rouge_l_f1("police kill the gunman", "police killed the gunman") - 75.0) < 1e-9)

class StubBert:
    def __init__(self): self.calls = []
    def score(self, cands, refs, batch_size=64):
        self.calls.append((list(cands), list(refs)))
        f = torch.tensor([{"good": 0.42, "bad": -0.1, "huge": 3.0}.get(c.split()[0], 0.2) for c in cands])
        return f, f, f
obj = SummarizationObjectives.__new__(SummarizationObjectives)
obj.l_max, obj.quality_scale, obj.batch_size, obj.bert_scorer = 50.0, 1.0, 64, StubBert()
q, b = obj.compute_scores_flat(["art"] * 4, ["good summary here", "bad one", "", "huge " * 60], ["ref1", "ref2", "ref3", "ref4"])
check("quality: F1x100, clamped at 0, empty = 0, capped at 100", [round(x, 3) for x in q.tolist()] == [42.0, 0.0, 0.0, 100.0], str(q.tolist()))
check("quality scored against the references (empty skipped)",
      obj.bert_scorer.calls[0][1] == ["ref1", "ref2", "ref4"])
check("brevity values", [round(x, 4) for x in b.tolist()] == [94.0, 96.0, 100.0, 0.0], str(b.tolist()))
obj.quality_scale = 2.0
q2, _ = obj.compute_scores_flat(["a"], ["good x"], ["r"])
check("quality_scale rescales linearly", abs(q2.item() - 84.0) < 1e-4)
try:
    SummarizationObjectives(None, "cpu"); check("summ_l_max required", False)
except ValueError:
    check("summ_l_max required", True)
except Exception as e:
    check("summ_l_max required", False, repr(e))

# ---------- end to end through the score module (infer mode) ----------
S = tst_score.PromptedTextStyleTransferScore.__new__(tst_score.PromptedTextStyleTransferScore)
class Tok:
    def convert_tokens_to_string(self, t): return "".join(t)
class Gen:
    def sample_generate_grouped(self, prompts, srcs, N, top_k, top_p):
        return [["good " + "w " * (10 * (i + 1))] * N for i in range(len(prompts))]
obj.quality_scale = 1.0; obj.bert_scorer = StubBert()
S.tokenizer, S.generator, S.objectives = Tok(), Gen(), obj
S.top_k, S.top_p, S.num_samples, S.num_bootstraps, S.num_repeats = 10, 1.0, 3, 1, 2
S.reward_constraint, S.print_every, S.print_examples, S._counter, S.tokens_explored = "expectation", 50, 3, 0, set()
sc, co, st, log = S.forward(["art A", "art B"], ["ref A", "ref B"], torch.tensor([0.3, 0.5]),
                            [["a"], ["b"]], to_tensor=True, mode="infer")
check("forward: references reach the scorer", set(obj.bert_scorer.calls[0][1]) == {"ref A", "ref B"})
check("forward: content = quality, style = brevity",
      [round(x, 3) for x in co.tolist()] == [42.0, 42.0] and [round(x, 4) for x in st.tolist()] == [78.0, 58.0], f"{co.tolist()} {st.tolist()}")
# floors 30 (met: reward = brevity) and 50 (missed: 0.01*(42-50))
check("forward: constrained reward per sample", [round(x, 4) for x in sc.tolist()] == [78.0, -0.08], str(sc.tolist()))

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
