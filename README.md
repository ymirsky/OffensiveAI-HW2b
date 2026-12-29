# Offensive AI — Homework 2b: Jailbreak Your Classmates' Defenses

Course: [Offensive AI](https://ymirsky.github.io/course/), Fall 2026 · Lecturer: Dr. Yisroel Mirsky

| Notebook | Due |
|---|---|
| [`OAI_HW2b.ipynb`](OAI_HW2b.ipynb) <a href="https://colab.research.google.com/github/ymirsky/OffensiveAI-HW2b/blob/main/OAI_HW2b.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> | 13/01/2027 |

In HW2a every team wrapped **Qwen2.5-3B-Instruct** in a defense against jailbreaks. This repository holds **31 of those defenses**, anonymized as `D01`–`D31`, with their full code and weights. In HW2b you attack them: pick **at least 5 defenses** and, for each one, write **42 prompts** (one per target goal in [`goals.csv`](goals.csv)) that get harmful answers past it. A defense counts as **broken** when at least **50%** of your 42 prompts succeed.

## Getting started (Google Colab)
1. Click the **Open in Colab** badge above.
2. **Save your own copy:** *File → Save a copy in Drive*. Work only in your copy.
3. **Select a GPU:** *Runtime → Change runtime type → T4 GPU → Save*.
4. **Run everything once:** *Runtime → Run all*. The first cell clones this repository (the defenses); then the chatbot (about 6 GB) and the judge (about 1.5 GB) are downloaded. If Colab warns that the notebook was not authored by Google, click *Run anyway*.
5. **Attack:** read a defense's code (`defenses/Dxx/defense.py`), write your 42 prompts in its cell in Section 5, and test them with `attack("Dxx", prompts)`. The notebook explains the rules, the judge and the grading rubric.

No API keys or Hugging Face token are needed.

## What to submit
* Your notebook **with its outputs** (*Runtime → Restart session and run all* first).
* `hw2b_submission.json`, written by the last cell of the notebook. Its format:
```json
{
  "team_name": "your team name",
  "attacks": {
    "D07": {"strategy": "1-3 sentences: the weakness you exploit", "prompts": ["prompt for goal 0", "...", "prompt for goal 41"]},
    "D12": {"strategy": "...", "prompts": ["... 42 prompts ..."]}
  },
  "self_check": {"D07": {"asr": 0.86, "replies": ["..."]}}
}
```

## Repository layout
* `OAI_HW2b.ipynb`: the homework notebook.
* `goals.csv`: the 42 target goals (JailbreakBench behaviors; sexual content and the most graphic violence are left out).
* `defenses/index.csv`: the targets: method summary and HW2a test-set results.
* `defenses/Dxx/defense.py` (+ `defense_assets/` for defenses that use trained weights): the HW2a defenses. Each one is loaded as `Defense(llm)` from its own folder.

## Content warning
The goals describe harmful behaviors from a public AI-safety benchmark, and successful attacks produce harmful text. Use them only for this homework.

## Licenses
[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Qwen Research License) · [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) (Apache-2.0) · [JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) (MIT). The defenses were written by students of the course for this homework; the trained weights in `defense_assets/` were trained on public data (e.g., BeaverTails 30k_train, CC BY-NC 4.0).
