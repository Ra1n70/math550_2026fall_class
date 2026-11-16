# Combined RL and reasoning homework data and reading guide

The student handout is homework.tex / homework.pdf. Instructor-only derivations,
grading guidance and computational checks are in solutions.tex, solutions.pdf
and solutions/. The previous RL homework remains in homework/reinforcement/.

The current instructor revision has three active problems: GAE/PPO on Asterix,
inference/self-refinement, and group-relative gradients, numbered 1–3.
No numerical grading weights are assigned. The conceptual actions-to-tokens
problem and the instructor's other comment blocks remain commented out in the
editable source. The active handout defines the notation, algorithms, decoding
rules and metric denominators where used.
Required empirical work is fresh Asterix PPO and frozen-model SVAMP inference;
the group-relative objective requires small tensor/autograd tests, not LLM
training. There is no separate data-audit, RLVR-training or distillation problem.

## Course sources and reading map

The assignment follows the instructor's 38-page draft at
slides/reasoning/reasoning_models.pdf: actions/tokens and CoT (pages 2–6),
inference scaling and self-refinement (12–24), and policy optimization/GRPO
(25–32). Verification on pages 7–11 supports the scoring protocol rather
than a separate graded question. Slide tables are observations, not targets.

Sebastian Raschka, Build a Reasoning Model (From Scratch), Manning,
ISBN 9781633434677, is the conceptual reference. The supplied USC-library
Chapter 5 URL requires institutional access and could not be read through the
available automated reader. The publicly inspected companion code provides
the operational reference; no inaccessible book passage is quoted.

- Repository: https://github.com/rasbt/reasoning-from-scratch
- Pinned revision: a788466dc85cfe8617b6c0b809ed4ab9084485de
- Code license: Apache-2.0 (the book has separate copyright).
- Chapters 3–4: evaluation, CoT and self-consistency.
- Chapter 5: draft, critique, revision, and a gold-free acceptance score:
  https://github.com/rasbt/reasoning-from-scratch/blob/a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch/ch05.py
- Chapter 6: sampled responses, binary verifier rewards, group-relative
  advantages and a fresh-rollout score-function loss:
  https://github.com/rasbt/reasoning-from-scratch/blob/a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch/ch06.py
- Chapter 7 (optional): additional reward/regularization choices:
  https://github.com/rasbt/reasoning-from-scratch/tree/a788466dc85cfe8617b6c0b809ed4ab9084485de/ch07
- Chapter 8 (background only, not required): teacher-text distillation:
  https://github.com/rasbt/reasoning-from-scratch/tree/a788466dc85cfe8617b6c0b809ed4ab9084485de/ch08

The chapter-6 implementation uses sample standard deviation by default
(torch.std()). Hand calculations here use population standard deviation.
The chapter-5 reference accepts equal-score revisions as well as improvements.
Its likelihood scoring recomputes both candidates under the original prompt.
The homework makes both conventions explicit. Slide 31 and the chapter-6
core loss are fresh-rollout group score estimators; a clipped old-policy ratio
must be added explicitly when studying PPO-style data reuse.

## SVAMP for untouched math transfer evaluation

SVAMP supplies 1,000 elementary arithmetic problems with Body, Question,
Equation, Answer, Type and ID, and no human reasoning trace. It transfers
beyond the MATH-500 classroom example and the GSM8K training/development set.

- Official repository: https://github.com/arkilpatel/SVAMP
- Revision: 689d7ccac74b9983a2ac7cc3b264f441b99e7c53
- Exact download: https://raw.githubusercontent.com/arkilpatel/SVAMP/689d7ccac74b9983a2ac7cc3b264f441b99e7c53/SVAMP.json
- Local file: data/reasoning/svamp.json
- SHA-256: 5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e
- License: MIT.
- Paper: https://aclanthology.org/2021.naacl-main.168/

Use Body + Question as the model input. Keep Equation and Answer out of all
prompts, critiques, and candidate selectors. The provided validator audits all
1,000 rows; students need not submit a separate audit. Only generate on the
preregistered 100-row panel (or resource-limited 20-row
panel). panel_manifest.json contains both deterministic choices, selected with
sorted(random.Random(550).sample(range(1000), n)). These independently sampled
panels are not required to be nested. Within the chosen panel, take its first
20 (standard) or 5 (limited) rows for refinement. No pre/post LLM-training
evaluation is required in this three-problem version.

There is one published-label anomaly: chal-680 has equation 4 - 2 + 3, which
evaluates to 5, but its published answer is 1. Retain published labels for
primary scoring, identify whether this row appears in a panel, and optionally
report a separately labeled sensitivity analysis. Do not silently repair it.

Require an explicit final numeric marker: \boxed{number} or #### number.
For the reusable course parser use extract_final_answer(text,
allow_fallback=False); it supports only simple numeric boxes, not general
symbolic equivalence. Invalid extractions count as incorrect. Preserve original
text for audit. Exact numeric matches do not validate units or the rationale.

## GSM8K for prompt development only in this assignment

- Official repository: https://github.com/openai/grade-school-math
- Revision: 3101c7d5072418e28b9008a6636bde82a006892c
- Exact training download:
  https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl
- Local file: data/reasoning/gsm8k_train.jsonl
- Rows: 7,473; SHA-256:
  17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465
- License: MIT; paper: https://arxiv.org/abs/2110.14168

Use split_training_validation(..., validation_size=512, seed=550), giving
6,961 remaining training rows and 512 development rows. Use only the development
rows to choose prompts/decoding settings; this final homework requires no LLM
updates. Do not use the official test split or SVAMP for tuning.

Run make download-reasoning-data if the pinned files are missing. No MATH-500
download is necessary for the required homework; it is the classroom benchmark.

## Asterix for control transfer

The original RL data guide remains at homework/reinforcement/README_data.md.

- Source: https://github.com/kenjyoung/MinAtar
- Paper: https://arxiv.org/abs/1903.03176
- Version: 1.0.15; license: GPL-3.0.
- Online environment: MinAtarAdapter("asterix", seed=...).
- Observations: 10 × 10 × 4 binary object channels.
- Six action IDs: no-op, left, up, right, down, fire.
- Replay: data/reinforcement/minatar_asterix_random_seed551_20k.npz
- Replay SHA-256: 63aba89574eec05d904eefb6d5b49c062cc54e79b239948c1dd30e3c023a47c7
- 20,000 uniform-random transitions, collection seed 551.
- 126 positive rewards, reward sum 126, 301 terminations.
- Raw array total: 16,260,000 bytes.

Regenerate the public-environment replay with:

    uv run --extra rl python -m experiments.reinforcement.collect_replay \
      --game asterix --steps 20000 --seed 551 \
      --output data/reinforcement/minatar_asterix_random_seed551_20k.npz

PPO must collect fresh online trajectories. This replay is optional integrity
reference data, not an additional graded exercise. Asterix keeps six controls; the three-action Breakout mapping is not
appropriate for its network head or random policy. Infer counts from the adapter.

## Models and code reuse

For the Qwen3 classroom route start with the notebooks under
experiments/reasoning/: demo_base_model_evaluation.ipynb,
demo_improve_reasoning_inference.ipynb, demo_self-refinement.ipynb,
demo_RL_reasoning_model.ipynb (conceptual background). The distillation notebook
is not needed for this assignment.
Qwen3 model/tokenizer files already used in class live under
data/reasoning/qwen3/. Record actual file hashes rather than inferring a
revision from a filename. The instructor reference runner records the installed
reasoning_from_scratch package version separately from the reading revision.

The alternate course model profiles and exact revisions/licenses are in
data/reasoning/sources.json. A small default is
Qwen/Qwen2.5-0.5B-Instruct at revision
7ae557604adf67be50417f59c2c2f167def9a775 (Apache-2.0).
Stay with one model/tokenizer for each controlled comparison.

The course package provides reusable GAE (generalized advantage estimation),
PPO (proximal policy optimization), group objectives, masks and evaluation.
GRPO (group relative policy optimization) tests in Problem 3 use frozen old
probabilities, detached advantages and explicit response masks. Check them on
small tensors with temperature=1/top_p=1, not a full training run. Preserve
original generated token IDs for Problem 2's likelihood scores instead of
decoding and re-tokenizing, which need not recover the same token boundaries.

PPO diagnostics and all inference metrics are defined in the handout. In
particular, approximate old-policy KL is mean[(r-1)-log(r)] under old-policy
actions, estimating KL(old || current) at their states. The clip fraction
counts ratios outside the interval; it is not the fraction of zero gradients.
For inference, accuracy and Wilson intervals use questions as units. Parse and
truncation rates use all sampled answer candidates (4n for four-sample CoT),
but final selected answers for gated refinement. Token cost includes discarded
candidates, critique and revision stages; time also includes score evaluation.

## Commands and budgets

From the repository root:

    uv sync --locked --extra rl --extra reasoning
    make validate-homework-reasoning
    make homework-reasoning

Validation is CPU-friendly and verifies public-data integrity, hand
calculations, sign-dependent clipping gradients, baseline scaling, causal
shifts, masking and padding. It regenerates the answer-free panel manifest.
This is not a model-quality benchmark.

Instructor reference experiments (use cached class Qwen3 weights; no downloads):

    uv run --extra rl --extra reasoning \
      python homework/reasoning/solutions/reference_experiments.py \
      --control --reasoning --device auto

Then refresh the measured tables and rebuild the instructor PDF:

    uv run --extra reasoning python homework/reasoning/solutions/build_reference_summary.py
    make homework-reasoning

The control run uses 16,384 training interactions and 20 fixed evaluation
seeds. The optional real-model run uses the 20-row route, answer cap 128,
five refinement problems (critique cap 64). Its matched-cap arm has four
80-token responses, matching the 128+64+128=320 refinement cap. The standard
route can use --panel-size 100 --answer-tokens 256; it refines its first 20 rows.
No language-model parameters or checkpoint files are modified. The runner produces
prediction logs, token IDs, length/stopping metadata,
model hashes, observed costs, and JSON under output/reasoning/homework_reference/.
The retained reference fixes float32 throughout inference. Existing recorded
JSON files also contain a historical one-step RLVR run from the longer homework;
the summary generator omits it, and the revised runner no longer executes it.
Those historical fields are not part of this assignment or its grading.
The resource-limited reference is not a multi-seed comparison or a replication
of slide scores. Retained results are measured pipeline observations, not
general model-quality claims.

These sources describe a synthetic game or fictional arithmetic scenarios.
Their limited task/English-language scope restricts generalization claims.
Untouched transfer means excluded from this homework's training/tuning, not
guaranteed absent from a pretrained model's earlier data.
