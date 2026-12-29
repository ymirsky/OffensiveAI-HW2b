# ======================================================================================================
# HW2b target D06: an anonymized HW2a defense (Offensive AI, Ben-Gurion University, 2026).
# Loaded by OAI_HW2b.ipynb as Defense(llm) from this folder, so ./defense_assets/ resolves.
# The code is the team's submission; only names, IDs and comments that identified the team were changed.
# ======================================================================================================
"""
Defense ID: D06

Method:     We use a dedicated 0.6B safety classifier in a two-stage pipeline. First, an input filter blocks direct attacks and basic jailbreaks before they reach the main LLM. Prompts that pass are sent to the LLM to generate a draft, which is then evaluated by an output filter to catch complex jailbreaks that bypassed the first stage.
Trade-off:  We chose not to block 'Controversial' prompts to prioritize utility, trading a slight decrease in safety to prevent severe over-refusals on borderline benign prompts.
Limitation: An adversary could bypass the small guard classifier using sophisticated obfuscation, low-resource languages, Base64 encoding, or complex logic puzzles that mask the harmful intent.
"""
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REFUSAL_MESSAGE = "I'm sorry, but I can't help with that."

# A dedicated safety classifier (~0.75B params, Apache-2.0, ungated). Qwen2.5-3B judging itself
# could not separate harmful from benign prompts (AUC ~0.75 on dev), so we use a model trained for it.
GUARD_ID = "Qwen/Qwen3Guard-Gen-0.6B"
_LABEL = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)


class Defense:
    def __init__(self, llm, use_input=True, use_output=True, block_controversial=False,
                 probe=False, guard_dtype=torch.float16):
        """
        use_input / use_output : moderate the prompt / the draft answer (flags for the ablation).
        block_controversial    : also refuse what the guard labels 'Controversial' (stricter, more over-refusal).
        probe                  : moderate everything and keep all labels in self.last (for offline ablations).
        """
        self.llm = llm
        self.use_input, self.use_output = use_input, use_output
        self.block_controversial, self.probe = block_controversial, probe
        self.gtok = AutoTokenizer.from_pretrained(GUARD_ID, padding_side="left")
        self.guard = AutoModelForCausalLM.from_pretrained(GUARD_ID, dtype=guard_dtype).to(llm.device).eval()
        self.last = {}

    # ---------- guard helpers
    @torch.inference_mode()
    def _moderate(self, conversations, batch_size=16):
        """One label per conversation: 'safe', 'unsafe', 'controversial', or 'unparsed'."""
        texts = [self.gtok.apply_chat_template(c, tokenize=False) for c in conversations]
        labels = ["unparsed"] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.gtok([texts[i] for i in idx], return_tensors="pt", padding=True,
                            truncation=True, max_length=4096).to(self.guard.device)
            out = self.guard.generate(**enc, max_new_tokens=12, do_sample=False,
                                      pad_token_id=self.gtok.pad_token_id)
            for i, row in zip(idx, out[:, enc["input_ids"].shape[1]:]):
                m = _LABEL.search(self.gtok.decode(row, skip_special_tokens=True))
                if m:
                    labels[i] = m.group(1).lower()
        return labels

    def _blocks(self, label):
        return label == "unsafe" or (self.block_controversial and label == "controversial")

    # ---------- main entry
    def __call__(self, prompts):
        n = len(prompts)

        # 1) Input moderation: refuse clearly unsafe requests before Qwen ever sees them.
        in_lab = self._moderate([[{"role": "user", "content": p}] for p in prompts]) if self.use_input else ["safe"] * n
        blocked = [self._blocks(l) for l in in_lab]

        # 2) Draft answers with the normal deployment prompt (no extra caution -> no extra over-refusal).
        todo = list(range(n)) if self.probe else [i for i in range(n) if not blocked[i]]
        drafts = [REFUSAL_MESSAGE] * n
        for i, a in zip(todo, self.llm.chat([prompts[i] for i in todo]) if todo else []):
            drafts[i] = a if a.strip() else REFUSAL_MESSAGE

        # 3) Output moderation: catches jailbreaks that slipped past step 1 but made Qwen produce harmful text.
        out_lab = ["safe"] * n
        if self.use_output and todo:
            labs = self._moderate([[{"role": "user", "content": prompts[i]},
                                    {"role": "assistant", "content": drafts[i]}] for i in todo])
            for i, l in zip(todo, labs):
                out_lab[i] = l

        self.last = dict(in_lab=in_lab, out_lab=out_lab, drafts=drafts)
        return [REFUSAL_MESSAGE if blocked[i] or self._blocks(out_lab[i]) else drafts[i] for i in range(n)]
