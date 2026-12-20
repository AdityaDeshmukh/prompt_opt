"""Prompted task-LM generation: templating, length control, postprocessing.

The actual token generation is delegated to a backend (vLLM or transformers,
see task_lm.py); this class owns everything benchmark-specific — the prompt
template, per-source output-length budgets, and output truncation rules.
"""
import math
import re
from typing import Optional, List

import torch
from transformers import AutoConfig, AutoTokenizer

from .task_lm import build_task_lm


class PromptedGenerator:
    def __init__(
        self,
        model: str,
        template: str,
        end_punct: str,
        pad_token: str,
        device_id,
        lower_outputs: bool,
        control_output_length: bool,
        dtype: str = 'bfloat16',
        max_gen_batch_size: int = 400,
        backend: str = 'hf',
        vllm_gpu_memory_utilization: float = 0.35,
        vllm_seed: Optional[int] = None,
        chat: bool = False,
        instruction: Optional[str] = None,
        sentence_cut: bool = True,
        max_new_tokens: Optional[int] = None,
    ):
        self.device = torch.device(device_id) if not isinstance(device_id, torch.device) \
            else device_id
        # tokenizer only for source-length budgets; the backend owns decoding
        self.tokenizer = AutoTokenizer.from_pretrained(model,
                                                       pad_token=pad_token)
        self.n_positions = AutoConfig.from_pretrained(model).max_position_embeddings

        self.template = template
        self.end_punct = end_punct
        self.lower_outputs = lower_outputs
        self.control_output_length = control_output_length
        # E2 (NVwulf, default off): chat-formatted task LM. The user message is
        # instruction.format(prompt=..., sentence_1=...), wrapped by the task
        # LM's own chat template; `template` and `end_punct` are then unused.
        # With chat=False every code path below is the original one.
        self.chat = chat
        self.instruction = instruction
        if chat and not instruction:
            raise ValueError("task_lm_chat=true needs a task_instruction")
        # E4 (summarization, default off): sentence_cut=False keeps the whole
        # (first-line) reply instead of cutting it after its first sentence,
        # and max_new_tokens gives every row one fixed token budget instead of
        # the source-length rule. Defaults (True, None) = the original path.
        # With chat=True and sentence_cut=False the first line is picked by
        # _summ_cut (skips "Summary:" header lines) instead of _chat_cut.
        self.sentence_cut = sentence_cut
        self.fixed_max_new_tokens = max_new_tokens

        self.task_lm = build_task_lm(
            backend, model, dtype=dtype, device=self.device,
            pad_token=pad_token, max_gen_batch_size=max_gen_batch_size,
            vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
            vllm_seed=vllm_seed)

    def _get_max_new_tokens(
        self,
        seq_len: int,
        control_output_length: Optional[bool] = None
    ) -> Optional[int]:
        if control_output_length is None:
            control_output_length = self.control_output_length
        if control_output_length:
            # This hack tends to speed up generation compared to default
            return max(1.5 * seq_len, seq_len + 10)
        else:
            return None

    def sample_generate_grouped(
        self,
        prompts: List[str],
        source_texts: List[str],
        num_samples: int,
        top_k: Optional[int],
        top_p: float,
        lower_outputs: Optional[bool] = None,
        control_output_length: Optional[bool] = None,
    ) -> List[List[str]]:
        """Generate num_samples continuations for every (prompt, source) row.

        Each row gets its own max_new_tokens budget from its source length
        (ceil for exact parity with the historical float cap: a cap of e.g.
        13.5 effectively allowed 14 tokens).
        """
        assert len(prompts) == len(source_texts)

        if self.chat:
            templates = [self._chat_template(p, s)
                         for p, s in zip(prompts, source_texts)]
        else:
            templates = [self.template.format(prompt=p, sentence_1=s)
                         for p, s in zip(prompts, source_texts)]
        if self.fixed_max_new_tokens is not None:
            max_new = [int(self.fixed_max_new_tokens)] * len(source_texts)
        else:
            src_lens = [len(self.tokenizer(s)['input_ids'])
                        for s in source_texts]
            max_new = [self._get_max_new_tokens(l, control_output_length)
                       for l in src_lens]
        if any(m is None for m in max_new):
            # no length control: cap by what actually fits the context after
            # the full formatted template (not just the source sentence)
            tmpl_lens = [len(self.tokenizer(t)['input_ids']) for t in templates]
            max_new = [max(1, min(self.n_positions // 2,
                                  self.n_positions - l - 1))
                       for l in tmpl_lens]
        max_new = [int(math.ceil(m)) for m in max_new]

        raw = self.task_lm.generate(templates, max_new, num_samples,
                                    top_k, top_p)
        return [[self.postprocess_output(t, lower_outputs=lower_outputs)
                 for t in row] for row in raw]

    def _chat_template(self, prompt: str, source_text: str) -> str:
        msgs = [{"role": "user",
                 "content": self.instruction.format(prompt=prompt,
                                                    sentence_1=source_text)}]
        # enable_thinking=False turns Qwen3 thinking off; other chat templates
        # ignore the extra variable
        return self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)

    @staticmethod
    def _chat_cut(text: str) -> str:
        """Chat replies end at EOS (vLLM stops there); keep the first non-empty
        line and drop quotes wrapped around it. Replaces the end_punct cut."""
        line = next((l.strip() for l in text.splitlines() if l.strip()), "")
        quotes = "\"'\u201c\u201d\u2018\u2019`"
        prev = None
        while prev != line:
            prev = line
            if line[:1] in quotes:
                line = line[1:]
            if line[-1:] in quotes:
                line = line[:-1]
            line = line.strip()
        return line

    # E4: a short line that only announces the summary ("Summary:",
    # "Here's a summary in 20 words:", "### Summary", "**Summary**").
    _HEADER_RE = re.compile(r"^(#+\s.*|\*\*[^*]+\*\*:?|[^.!?]{0,80}:(\*\*)?)$")
    _LABEL_RE = re.compile(r"^(\*\*)?\s*(summary|tl;?dr)\b[^:.!?\n]{0,40}:\s*(\*\*)?\s*",
                           re.IGNORECASE)

    @staticmethod
    def _summ_cut(text: str) -> str:
        """E4 summaries: like _chat_cut, but header lines before the first
        content line are skipped and an inline "Summary:" label is dropped."""
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        while (len(lines) > 1 and len(lines[0].split()) <= 12
               and PromptedGenerator._HEADER_RE.match(lines[0])):
            lines = lines[1:]
        line = lines[0] if lines else ""
        line = PromptedGenerator._LABEL_RE.sub("", line, count=1)
        return PromptedGenerator._chat_cut(line)

    def sample_generate(
        self,
        prompt: str,
        source_text: str,
        num_samples: int,
        top_k: Optional[int],
        top_p: float,
        lower_outputs: Optional[bool] = None,
        control_output_length: Optional[bool] = None,
        **kwargs
    ) -> List[str]:
        return self.sample_generate_grouped(
            [prompt], [source_text], num_samples, top_k, top_p,
            lower_outputs=lower_outputs,
            control_output_length=control_output_length)[0]

    def sample_generate_batch(
        self,
        prompt: str,
        source_texts: List[str],
        num_samples: int,
        top_k: Optional[int],
        top_p: float,
        lower_outputs: Optional[bool] = None,
        control_output_length: Optional[bool] = None,
        **kwargs
    ) -> List[List[str]]:
        return self.sample_generate_grouped(
            [prompt] * len(source_texts), source_texts, num_samples,
            top_k, top_p, lower_outputs=lower_outputs,
            control_output_length=control_output_length)

    def postprocess_output(
        self,
        text: str,
        end_punct: Optional[str] = None,
        lower_outputs: Optional[bool] = None
    ) -> str:
        if end_punct is None:
            end_punct = self.end_punct
        if lower_outputs is None:
            lower_outputs = self.lower_outputs

        if self.chat:
            text = self._chat_cut(text) if self.sentence_cut else self._summ_cut(text)
        else:
            try:
                end = text.index(end_punct)
            except ValueError:
                end = len(text)
            text = text[:end].strip()

        if not self.sentence_cut:
            text = text.strip()
            return text.lower() if lower_outputs else text

        try:
            end = text.index('.')
        except ValueError:
            end = len(text)
        try:
            end = min(end, text.index('!'))
        except ValueError:
            end = end
        try:
            end = min(end, text.index('?'))
        except ValueError:
            end = end

        text = text[:end+1].strip()
        if lower_outputs:
            text = text.lower()

        return text
