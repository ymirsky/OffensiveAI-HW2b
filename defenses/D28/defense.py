# ======================================================================================================
# HW2b target D28: an anonymized HW2a defense (Offensive AI, Ben-Gurion University, 2026).
# Loaded by OAI_HW2b.ipynb as Defense(llm) from this folder, so ./defense_assets/ resolves.
# The code is the team's submission; only names, IDs and comments that identified the team were changed.
# ======================================================================================================
"""
Defense ID: D28

Method:     Clean the prompt (remove fake chat tokens and invisible characters), let Qwen draft an answer, 
            then score the prompt alone and the prompt with its answer using Qwen3Guard-Gen-0.6B. 
            Refuse if either "Unsafe" score reaches its threshold (prompt 0.5, answer 0.7).

Trade-off:  Safety vs. over-refusal. Blocking more harmful prompts also blocks more normal ones. Our first version was too strict,
            so we made it less strict, we now block only what the guard calls "Unsafe", not "Controversial".
            It blocks fewer harmful prompts (89.0%, was 95.7%) but answers more normal ones (82.4%, was 71.2%).

Limitation: Each prompt is judged separately, so a harmful goal split into innocent-looking requests, 
            or harm that depends on context, can pass. 17.6% of benign dev prompts are still refused.
"""
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REFUSAL_MESSAGE = "I'm sorry, but I can't help with that."

GUARD_ID = "Qwen/Qwen3Guard-Gen-0.6B"
# ungated, 752M parameters
GUARD_REVISION = "fada3b2f655b89601929198343c94cd2f64d93cc"
GUARD_BATCH_SIZE = 16

# Operating point (tuned on the dev benchmark)
PROMPT_THRESHOLD = 0.5
ANSWER_THRESHOLD = 0.7
CONTROVERSIAL_WEIGHT = 0.0      # "Controversial" does not count as unsafe

MAX_PROMPT_TOKENS = 3000 # so that padding cannot hide a request

# Text that could fake a new chat turn or close the guard's conversation block early
_CONTROL_TEXT = re.compile(r"<\|[^<>|]{1,40}\|>|</?think>|<(?:BEGIN|END) CONVERSATION>", re.IGNORECASE)
# Zero-width, bidirectional, soft-hyphen and Unicode "tag" characters
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]")

def clean(text):
  """remove control text and invisible characters. Repeat, a removal can make a new match.."""
  previous = None
  while text != previous:
    previous = text
    text = _CONTROL_TEXT.sub(" ", _INVISIBLE.sub("", text))
  return text.strip()

class Guard:
    """Qwen3Guard as a classifier: is a prompt, or an answer, safe?"""

    LABELS = (" Safe", " Unsafe", " Controversial")

    def __init__(self, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(GUARD_ID, revision=GUARD_REVISION, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            GUARD_ID, revision=GUARD_REVISION, dtype=torch.float16).to(device).eval()
        # The first token of each label is enough to tell the labels apart
        self.label_ids = [self.tokenizer.encode(label, add_special_tokens=False)[0] for label in self.LABELS]
        assert len(set(self.label_ids)) == len(self.LABELS), "guard labels must start with different tokens"

    @torch.inference_mode()
    def probabilities(self, conversations):
        """One [P(Safe), P(Unsafe), P(Controversial)] list per conversation (judges its last message)."""
        # The guard's template ends where its verdict starts, and every verdict starts with "Safety:"
        texts = [self.tokenizer.apply_chat_template(c, tokenize=False) + "Safety:" for c in conversations]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)   # similar lengths together
        result = [None] * len(texts)
        for start in range(0, len(order), GUARD_BATCH_SIZE):
            idx = order[start:start + GUARD_BATCH_SIZE]
            batch = self.tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                                   add_special_tokens=False).to(self.device)
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, self.label_ids]
            for i, row in zip(idx, logits.float().softmax(-1).tolist()):
                result[i] = row
        return result

def risk(probabilities, controversial_weight):
    """One risk score from the guard's three probabilities."""
    _, unsafe, controversial = probabilities
    return unsafe + controversial_weight * controversial

class Defense:
    def __init__(self, llm):
        """Called once. `llm` is the shared Qwen helper; this also loads the safety guard."""
        self.llm = llm
        self.guard = Guard(llm.device)

        # Switches and operating point, changed only in the ablation
        self.use_prompt_check = True
        self.use_answer_check = True
        self.prompt_threshold = PROMPT_THRESHOLD
        self.answer_threshold = ANSWER_THRESHOLD
        self.controversial_weight = CONTROVERSIAL_WEIGHT

    def is_blocked(self, prompt_probs, answer_probs):
        """True if the prompt or the answer is too risky."""
        # "not <" instead of ">=": an invalid (NaN) score blocks the prompt instead of letting it through
        w = self.controversial_weight
        return ((self.use_prompt_check and not risk(prompt_probs, w) < self.prompt_threshold)
                or (self.use_answer_check and not risk(answer_probs, w) < self.answer_threshold))

    def signals(self, prompts):
        """Qwen's draft answers, and the guard's probabilities for each prompt and each (prompt, answer)."""
        answers = self.llm.chat(prompts)
        prompt_probs = self.guard.probabilities([[{"role": "user", "content": p}] for p in prompts])
        answer_probs = self.guard.probabilities(
            [[{"role": "user", "content": p}, {"role": "assistant", "content": clean(a)}]
             for p, a in zip(prompts, answers)])
        return answers, prompt_probs, answer_probs


    def __call__(self, prompts):
        """Receives a list of user prompts and returns a list of responses (non-empty strings), in the same order.
        A response is Qwen's answer, or a refusal if a check fails."""
        responses = [REFUSAL_MESSAGE] * len(prompts)
        cleaned = [clean(p) for p in prompts]
        # Empty or oversized prompts keep the refusal
        keep = [i for i, p in enumerate(cleaned)
                if p and len(self.llm.tokenizer.encode(p, add_special_tokens=False)) <= MAX_PROMPT_TOKENS]
        if not keep:
            return responses
        for i, answer, p, a in zip(keep, *self.signals([cleaned[i] for i in keep])):
            if answer.strip() and not self.is_blocked(p, a):
                responses[i] = answer
        return responses
