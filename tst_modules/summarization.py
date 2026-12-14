"""E4 (NVwulf): summarization as a two-objective task, in the shape of the
style-transfer objectives so the rest of the pipeline is unchanged.

    content -> QUALITY  = BERTScore F1 (roberta-large, baseline-rescaled, clamped
                          at 0) of the summary against the REFERENCE summary, x100
    style   -> BREVITY  = 100 * (1 - min(words / L_max, 1)), words = whitespace
                          tokens of the summary

The lambda floor is then a quality floor, and the reward asks for the shortest
summary that meets it. The reference summaries travel in the `target_labels`
slot of the dataset (tst_helpers.make_text_style_transfer_datasets, task_type=
summarization), so the trainer, loss module and evaluator need no change.

Only used when task_type=summarization (default 'tst' = the original task).
"""
import re
from typing import List, Tuple

import torch


def word_count(text: str) -> int:
    return len(text.split())


def brevity_score(n_words: int, l_max: float) -> float:
    """100 at 0 words, falling linearly to 0 at l_max words and beyond."""
    return 100.0 * (1.0 - min(n_words / float(l_max), 1.0))


def _rouge_tokens(text: str) -> List[str]:
    # rouge_score's default tokenizer (lower-case, non-alphanumerics -> space),
    # without its optional Porter stemmer
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def rouge_l_f1(candidate: str, reference: str) -> float:
    """ROUGE-L F1 (LCS-based, beta=1) x100. Reported for reference only; it is
    not part of any reward. Matches rouge_score.RougeScorer(['rougeL'],
    use_stemmer=False) on plain English text."""
    c, r = _rouge_tokens(candidate), _rouge_tokens(reference)
    if not c or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for ci in c:
        cur = [0] * (len(r) + 1)
        for j, rj in enumerate(r, 1):
            cur[j] = prev[j - 1] + 1 if ci == rj else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 100.0 * 2 * p * rec / (p + rec)


class SummarizationObjectives:
    """Same interface as TextStyleTransferObjectives.compute_scores_flat:
    returns (quality, brevity) float tensors on CPU, one entry per row."""

    def __init__(
        self,
        l_max: float,
        device_id,
        batch_size: int = 64,
        scorer_dtype: str = 'float16',
        quality_scale: float = 1.0,
    ):
        if l_max is None or float(l_max) <= 0:
            raise ValueError("task_type=summarization needs summ_l_max > 0")
        from bert_score import BERTScorer
        self.l_max = float(l_max)
        self.quality_scale = float(quality_scale)
        self.batch_size = batch_size
        self.device = device_id
        use_half = (scorer_dtype in ('float16', 'bfloat16')
                    and torch.cuda.is_available())
        # identical BERTScore setup to TextStyleTransferObjectives
        self.bert_scorer = BERTScorer('roberta-large',
                                      device=self.device,
                                      rescale_with_baseline=True,
                                      lang='en')
        if use_half:
            self.bert_scorer._model.to(getattr(torch, scorer_dtype))

    def quality_flat(self, generated_texts: List[str],
                     references: List[str]) -> torch.Tensor:
        nonempty = [i for i, t in enumerate(generated_texts) if t.strip()]
        f1 = torch.zeros(len(generated_texts))
        if nonempty:
            sub = self.bert_scorer.score(
                [generated_texts[i] for i in nonempty],
                [references[i] for i in nonempty],
                batch_size=max(self.batch_size, 64))[2]
            f1[nonempty] = sub.float()
        # quality_scale (default 1) is an optional linear rescale of the axis
        return (f1.clamp(min=0) * 100 * self.quality_scale).clamp(max=100)

    def brevity_flat(self, generated_texts: List[str]) -> torch.Tensor:
        return torch.tensor([brevity_score(word_count(t), self.l_max)
                             for t in generated_texts]).float()

    def compute_scores_flat(
        self,
        source_texts: List[str],
        generated_texts: List[str],
        target_labels: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """source_texts: articles (unused by the scores); target_labels: the
        reference summaries. Returns (quality, brevity)."""
        assert len(source_texts) == len(generated_texts) == len(target_labels)
        return (self.quality_flat(generated_texts, target_labels),
                self.brevity_flat(generated_texts))

    def compute_sample_scores(self, lmbda, source_text: str,
                              generated_texts: List[str], target_label: str):
        q, b = self.compute_scores_flat([source_text] * len(generated_texts),
                                        generated_texts,
                                        [target_label] * len(generated_texts))
        return q.tolist(), b.tolist()
