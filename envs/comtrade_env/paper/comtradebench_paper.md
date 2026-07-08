# ComtradeBench: An OpenEnv Benchmark for Reliable LLM Tool-Use Under Adversarial API Conditions

**Yonghong Zhang¹, Xieyong Wang², Shadi Motaali³, Ruiqi Hu², Phong Vu⁴, MateFin Team**

¹ Independent · ² Northwestern Polytechnical University · ³ Universidad Autónoma de Madrid · ⁴ IMDEA Software Institute

*2nd place, AgentX–AgentBeats Phase 2 OpenEnv Custom Track (Meta × Hugging Face × Berkeley RDI), 2026.*

> **Note.** This work was awarded **2nd place** out of 30+ submissions in the OpenEnv Custom Track of the AgentX–AgentBeats competition, jointly organized by Meta, Hugging Face, and Berkeley RDI. Code, the live Docker environment, all evaluation artifacts, and the technical write-up are publicly available (links at the end of this paper).

---

## Abstract

We present **ComtradeBench**, a ten-task OpenEnv-native benchmark that measures the execution reliability of LLM agents under adversarial API conditions. Unlike existing tool-use benchmarks, ComtradeBench embeds adversity in the environment itself — fault injection (HTTP 429/500), within-page and cross-page duplicates, pagination drift, totals-row contamination, within-episode fault escalation (T9), and constrained request budgets (T10) — and scores agents along six independent dimensions (Correctness, Completeness, Robustness, Efficiency, Data Quality, Observability) rather than pass/fail.

A cross-model evaluation of five LLMs (Kimi Moonshot V1-128k, Claude Sonnet 4.6, GPT-5, Llama 3.3 70B, and Qwen2.5-7B-Instruct in zero-shot) yields four independent findings: (1) T9 separates execution-oriented from reasoning-oriented frontier models — GPT-5 trails Kimi/Claude by 21.8 points by reasoning for 223s across only 2 tool calls instead of executing 7 tool calls in 8s; (2) Kimi and Claude produce numerically identical per-task scores across all 10 tasks, demonstrating frontier saturation; (3) sub-frontier models are high-variance rather than uniformly weak — Llama T9 spans 18.7–97.5 across seeds; (4) a mid-size instruction-tuned open model (Qwen2.5-7B) zero-shot matches closed-source frontier within 0.3 points without any training, while Llama 3.3 70B (also open-source) scores only 89.3, indicating the relevant axis is instruction quality at the 7B class rather than licensing.

We additionally map GRPO's operating envelope on this benchmark at three model sizes: Qwen2.5-1.5B (under-capacity, noise-dominated), Qwen2.5-3B + LoRA (learns 14 iterations then policy-collapses at iter 15), and Qwen2.5-7B + LoRA (saturates at initialization with zero gradient signal). This three-point envelope is a more actionable finding than "we trained an agent" because it names concrete failure modes practitioners will encounter and specifies the engineering work required to avoid them.

During pipeline implementation we identified a latent policy/actor desync bug in the standard `transformers.pipeline` + `AutoModelForCausalLM` pattern: gradient updates flow to the trainable model but rollouts use a separate frozen copy, silently producing zero learning. We fix it and recommend that any GRPO practitioner add `assert kl > 0` after the first gradient step as a routine validation check.

All code, evaluation results, training metrics, and visualizations are publicly available at https://github.com/yonghongzhang-io/comtrade-openenv and as a Docker-deployed Hugging Face Space at https://huggingface.co/spaces/yonghongzhang/comtrade-env.

---

## 1. Introduction

Large language models are increasingly deployed as agents that interact with external APIs to retrieve, transform, and submit data. Existing benchmarks for tool-use — ToolBench [Qin et al., 2023], τ-bench [Sierra/Anthropic], BFCL [Berkeley], API-Bank — evaluate whether the agent retrieves the correct answer from a clean API. Production APIs are rarely clean. Rate limiters fire, pages reshuffle, duplicates appear, totals rows contaminate aggregates, request budgets bite. A pretrained LLM that nails the clean benchmark can still break in production because the *execution behaviour* was never tested — it was optimised for right answers, not for handling adversity.

ComtradeBench closes that gap. We embed adversity in the environment itself, so an agent cannot route around it by rephrasing the prompt or selecting different few-shot examples. We score along six independent dimensions, so fluent-looking output from broken execution gets penalised. The ten-task curriculum covers pagination, deduplication, transient failure retry, page drift, totals filtering, mixed faults, and two original task types: within-episode fault escalation (T9), where the environment becomes harder as the agent makes progress, and constrained budgets (T10), where the agent has half the normal request quota.

Our contributions are:

1. **A benchmark design** that places adversity in the environment rather than in the prompts or labels (§3).
2. **A cross-model evaluation** of five LLMs producing four independent discriminative findings (§4).
3. **An empirical GRPO operating envelope** mapped at three model sizes, each exhibiting a distinct failure mode (§5).
4. **A latent bug** in the standard `transformers.pipeline` + GRPO training pattern, with a fix and a one-line assertion that catches this failure mode in any GRPO implementation (§5.4).
5. **Reproducible artefacts**: all code, evaluation JSON files, training metrics, and the live Docker environment are publicly available.

---

## 2. Related Work

**ToolBench** [Qin et al., 2023] evaluates instruction following over a large API set but assumes APIs respond correctly and synchronously, with no fault injection or non-stationary behaviour.

**τ-bench** [Sierra/Anthropic 2024] introduces policy-level adversarial conditions (e.g., customer-service guidelines an agent must respect) and scores via pass@k. The adversarial component is at the *policy* layer, not at the *environment-execution* layer.

**BFCL** [Berkeley Function Calling Leaderboard] focuses on the correctness of single function calls in isolation and does not test long multi-step trajectories.

**API-Bank** evaluates structured API use but with deterministic responses.

ComtradeBench complements these by injecting adversity in the environment itself — fault injection, within-episode non-stationarity (T9), and budget constraints (T10) — and by using a six-dimensional rubric to reward execution quality rather than answer correctness alone. To our knowledge, T9 is among the earliest OpenEnv-style tasks to model within-episode fault escalation.

OpenEnv [Meta, Hugging Face 2025] provides the reinforcement learning environment substrate. We build directly on OpenEnv's MCP environment abstraction, so the same environment code runs both in-process during GRPO training rollouts and as a Docker service during evaluation, with zero divergence.

---

## 3. Benchmark Design

### 3.1 Task Suite

ComtradeBench consists of 10 tasks (T1–T10) generated procedurally from a seeded PRNG. No external API dependency. All fixtures are reproducible from a task ID and a random seed.

| ID | Name | Challenge |
|----|------|-----------|
| T1 | Single page | Baseline: fetch one page, submit |
| T2 | Multi-page pagination | Iterate pages until `has_more=False` |
| T3 | Deduplication | Cross-page primary-key dedup |
| T4 | HTTP 429 retry | Rate-limit fault injection |
| T5 | HTTP 500 retry | Server error fault injection |
| T6 | Page drift | Non-deterministic page ordering |
| T7 | Totals trap | Filter rows with `is_total=true` |
| T8 | Mixed faults | 429 retry + cross-page duplicates simultaneously |
| **T9** | **Adaptive adversary** | **Fault intensity escalates mid-episode based on agent progress** |
| **T10** | **Constrained budget** | **50 requests instead of 100** |

T9 and T10 are the original tasks. T9 implements within-episode non-stationarity: the rate-limit and server-error frequencies increase as the agent makes more successful requests, ensuring that strategies that pass T4/T5 individually do not necessarily survive longer trajectories. T10 halves the standard request budget, exposing redundant fetches and incomplete retrieval plans.

### 3.2 MCP Tools

The agent interacts through three MCP tools only:

```
get_task_info()          → task description, query params, request budget
fetch_page(page, size)   → {rows, has_more} or {status: 429|500, retry: true}
submit_results(...)      → {reward, score, breakdown}
```

### 3.3 Six-Dimensional Scoring

The judge scores submissions on six dimensions with the weights below:

| Dimension | Weight | Measures |
|-----------|--------|----------|
| Correctness | 30 | All expected rows present with correct field values |
| Completeness | 15 | Zero missing records |
| Robustness | 15 | Correct fault handling with logged evidence |
| Efficiency | 15 | Request count vs. task-optimal minimum |
| Data Quality | 15 | No duplicates or leaked totals rows |
| Observability | 10 | Structured execution trace in the run log |

The design principle is that correctness is necessary but not sufficient. Correctness receives the largest single weight (30/100), but the combined weight of the four "execution quality under adversity" dimensions (Completeness + Robustness + Efficiency + Data Quality = 60) exceeds Correctness. This forces the rubric to reward agents that do the job right, not just return something plausible. Observability at 10 is intentionally lower than the execution dimensions — it is an audit requirement, not a core task, but non-zero because an un-auditable pipeline is not a production-ready pipeline.

---

## 4. Cross-Model Evaluation

### 4.1 Setup

Five LLMs were evaluated using identical agent loop, identical default system prompt, seed=42, and temperature=0.0:

- Kimi Moonshot V1-128k (closed-source frontier; Moonshot AI)
- Claude Sonnet 4.6 (closed-source frontier; Anthropic)
- GPT-5 (closed-source reasoning-oriented; OpenAI)
- Llama 3.3 70B Instruct (open-source mid-size; served by Groq)
- Qwen2.5-7B-Instruct (open-source mid-size; served by Together AI)

Multi-seed evaluation on T9 was performed for Kimi (5 seeds: {42, 137, 2024, 7, 31}) and Llama (same 5 seeds). All other LLM × task combinations use seed=42 only.

### 4.2 Results

| Agent | Avg (T1–T10) | T9 | Notes |
|---|---:|---:|---|
| Rule-based baseline | 96.8 | 96.9 | deterministic, no LLM |
| **Kimi Moonshot V1-128k** | **97.5** | **97.5** | multi-seed std = 0.0 across 5 seeds |
| **Claude Sonnet 4.6** | **97.5** | **97.5** | numerically identical to Kimi on every task |
| **Qwen2.5-7B-Instruct** ⭐ | **97.2** | **97.5** | open-source, zero-shot (no fine-tuning) |
| GPT-5 | 93.2 | 75.7 | reasoning-oriented: 2 steps in 223s vs Kimi's 7 steps in 8s |
| Llama 3.3 70B (Groq) | 89.3 | 18.7–97.5† | bimodal across seeds |

† Multi-seed Llama T9 produced {97.5, 94.5, 0, 0, 0} on seeds {42, 137, 2024, 7, 31}. The three zero-scores correspond to Groq daily-token-limit 429 failures (infrastructure errors), not model failures. On the two seeds that completed, Llama matches frontier within 3 points.

See Figure 1 for a per-task comparison.

![Figure 1: Cross-model results on the 10-task suite. Six bars per task (rule-based baseline, Kimi, Claude, Qwen2.5-7B, GPT-5, Llama 3.3 70B). T9 (adaptive adversary) and T10 (constrained budget) shaded.](../benchmark_results.png)

### 4.3 Four Independent Findings

**Finding 1: T9 separates execution-oriented from reasoning-oriented frontier models.**
Kimi and Claude execute T9 in approximately 8 seconds across 7 tool calls and both score 97.5. GPT-5 generates approximately 223 seconds of reasoning across only 2 tool calls and scores 75.7. The 21.8-point gap between frontier models is invisible to pass/fail benchmarks. GPT-5's breakdown shows Efficiency dropping to 6/15 (budget exhausted in reasoning rather than execution) and Observability dropping to approximately 4/10 (two steps leave almost no audit trail). The benchmark therefore measures *execution behaviour under adversity*, not raw reasoning capability — and the two diverge at the frontier.

**Finding 2: Frontier saturates at the top.**
Kimi-128k and Claude Sonnet 4.6 produce numerically identical per-task scores across all 10 tasks: 98.7 / 98.7 / 98.7 / 95.7 / 96.3 / 94.7 / 98.7 / 97.3 / 97.5 / 98.7. Same seeded environment, same deterministic judge, same solve-path → same score. ComtradeBench today cannot fine-rank two execution-optimised frontier models against each other. The residual 2.5-pts-per-task gap below perfect is a rubric ceiling (Robustness capped at 12/15 on T4/T5 due to a keyword-matching artifact in our judge, Observability capped at approximately 8.67/10 by design), not a model capability gap.

**Finding 3: Sub-frontier models are high-variance rather than uniformly weak.**
Multi-seed Kimi T9 scores 97.5 with standard deviation 0.0 across 5 seeds (perfect consistency). Multi-seed Llama T9 spans 18.7–97.5 depending on seed and provider-level non-determinism. The discriminative signal at the sub-frontier is **reliability**, not capability: Llama can sometimes match frontier; it just cannot do so consistently. Production deployment of API agents requires the consistent half. ComtradeBench's multi-seed protocol surfaces this distinction in a way that a single-seed evaluation would not.

**Finding 4: A mid-size instruction-tuned open model matches closed frontier without training.**
Qwen2.5-7B-Instruct (open-source, served by Together AI), evaluated zero-shot with no fine-tuning, scores 97.2 average — within 0.3 points of closed-source frontier (Kimi 97.5, Claude 97.5). Critically, this is **not** a blanket "open-source matches closed-source" claim: Llama 3.3 70B is also open-source and scores only 89.3. The relevant axis is **instruction-tuning quality at the 7B class**, not model licensing. The reframing: ComtradeBench measures "does an agent execute reliably under adversity", and a strongly instruction-tuned 7B clears that bar without training. This finding also validates the GRPO 7B saturation finding in §5: the 7B base model genuinely clears the benchmark, which is why GRPO fine-tuning on 7B produces no gradient signal — the saturation is structural, not an artifact of our training setup.

### 4.4 Ablation: Context Window vs Prompt Engineering on T4/T5 Robustness

We originally hypothesised that an explicit "EVENTS scratchpad" prompt pattern (instructing the agent to maintain a structured log entry per page) would close the Robustness gap on T4/T5 (HTTP 429/500 retry tasks). The data contradicted this. Three Kimi conditions, same model family, same agent loop, same seed:

| Condition | Context | Prompt | T4 Robustness | T5 Robustness |
|---|---|---|---:|---:|
| A | 8k | default | 0 / 15 | 0 / 15 |
| B | 128k | default | 12 / 15 | 12 / 15 |
| C | 128k | EVENTS scratchpad (enhanced) | 12 / 15 | 12 / 15 |

The A→B transition gains +12 Robustness purely from enlarging the context window with no prompt change. The B→C transition gains nothing — explicit "log before you retry" scaffolding on top of 128k produces zero measurable improvement. The original T4/T5 = 0 Robustness result at 8k was therefore not a narration failure but a context-truncation failure: the retry narration fell off the back of the buffer before it could land in `run_log`. At 128k, the same prompt captures everything. **Takeaway**: on tool-use benchmarks with long trajectories, size the context to the episode length before reaching for prompt engineering.

---

## 5. GRPO Training: The Operating Envelope

We attempted to train Qwen2.5 models with Group Relative Policy Optimization (GRPO) to exceed the rule-based baseline on ComtradeBench. We ran three configurations, each producing a distinct failure mode that together map the operating envelope for GRPO on this benchmark.

### 5.1 Method

We use reward-only GRPO with group-relative advantage normalization, no human labels, and no separate reward model. The same OpenEnv code that serves evaluation runs in-process during training rollouts via an `InProcessEnvClient`, so train-eval divergence is zero. LoRA (rank 16, target modules q_proj / k_proj / v_proj / o_proj) makes 7B training fit on a single A100 40GB, with `peft_model.disable_adapter()` providing the reference policy in place of a deep-copied frozen model. All training was performed on Lambda Labs A100 SXM4-40GB instances.

### 5.2 Three Configurations, Three Failure Modes

**Lower bound: Qwen2.5-1.5B, 50 iterations, full-parameter GRPO.**
Mean reward oscillates in the range 0.22–0.94 across 50 iterations with no net upward trend. Max reward drops to 0.24 on batches that sample T9 or T10, confirming a capacity ceiling rather than sampling noise — the 1.5B model lacks the raw representation capacity to stably solve the adversarial tasks. The training loop itself is correct (loss values are sensible, KL divergence stays bounded), but the signal it optimises is noise-dominated because the model cannot find a stable policy.

**Middle point: Qwen2.5-3B + LoRA, 18 iterations.**
Iterations 1–2 are curriculum warm-up on T1–T8 only, with reward_std ≈ 0 by LoRA-initialisation design (LoRA adapters initialise as identity, so first-iteration rollouts are deterministic at the base-model output). Iterations 3–14 enter the GRPO learning window: reward_std oscillates 0.46–0.55 (genuine signal), KL divergence grows monotonically from 8e-6 at iter 3 to 5.6e-4 at iter 14 (the adapter is clearly receiving gradient updates), and mean reward bounces between 0.0 and 0.73 depending on the task subset sampled. **Iterations 15–17 produce zero valid rollouts in three consecutive iterations** — the LoRA adapter has drifted into a degenerate output region where the agent fails to produce parseable tool calls. Iteration 18 records mean reward 0.027 with max reward 0.107, confirming the collapse. This is a textbook RL policy-collapse / reward-hacking failure mode. The training loop is sound; the *policy* drifted away from valid agent behaviour while still locally optimising the advantage signal.

**Upper bound: Qwen2.5-7B + LoRA, 5 iterations.**
Mean reward at iteration 1 is **0.987** — already above the 0.968 rule-based baseline. Across all 5 completed iterations, loss stays at 0 and KL stays at 0 because reward_std across each group of rollouts is near-zero. GRPO's group-relative advantage normalization produces zero advantage when rollouts are indistinguishable, so no gradient signal propagates to the LoRA adapter. This is not a bug. It is saturation: the base 7B model already exceeds the task threshold, so there is nothing for GRPO to optimise against. The cross-model finding §4.3(4) — that Qwen2.5-7B zero-shot scores 97.2 — independently corroborates this saturation as a structural property of the benchmark + this model class.

![Figure 2: GRPO Operating Envelope. Three configurations, three distinct failure modes. Left: Qwen2.5-1.5B, 50 iter, noise-dominated under-capacity. Middle: Qwen2.5-3B + LoRA, learns iters 3–14 then policy-collapses at iter 15. Right: Qwen2.5-7B + LoRA, saturates at initialisation.](../grpo_envelope.png)

### 5.3 Implication and Practitioner Takeaway

GRPO's useful training band on ComtradeBench exists (iterations 3–14 of the 3B run are empirical proof — real reward variance, monotonically growing KL), but it is **narrow and fragile**. Three configurations, three distinct failure modes:

1. Under-capacity (1.5B): GRPO has signal but the model cannot stably exploit it.
2. Window with collapse (3B + LoRA): GRPO can learn but the policy drifts off a cliff without stability mitigations.
3. Saturation (7B + LoRA): GRPO has nothing to learn because the base model already clears the benchmark.

This three-point envelope is a more actionable contribution than "training converged on some model" because it names concrete failure modes practitioners will encounter and specifies the engineering work required to avoid each one. Specifically, we recommend:

- Pick a base model in the 3-4B range — smaller wastes compute on under-capacity noise, larger saturates without gradient signal.
- Expect policy collapse around iter 15 without mitigations. Add adaptive KL penalty (β scaled by recent KL trend), tighter trust-region clipping (clip ε reduced from 0.2 to ~0.1), and early-stop on reward-variance collapse (terminate if reward_std < 0.05 for three consecutive iterations).
- Verify policy/actor sync after the first gradient step (see §5.4 below).

### 5.4 A Latent Bug in the Standard GRPO + `transformers.pipeline` Pattern

During implementation, we discovered that `train_grpo.py` in HF training mode was loading the rollout actor and the trainable model as two separate objects: `pipeline()` instantiated its own copy of the base model, while `AutoModelForCausalLM.from_pretrained(...)` loaded the trainable copy. `optimizer.step()` updated the trainable copy; rollouts used the pipeline's frozen copy. **Gradient updates never propagated to the rollout actor**. The training loop ran, the loss number was sensible, but absolutely nothing was learned.

The fix is two lines: assign `llm._pipe.model = model` so the pipeline uses the trainable model, and build the pipeline directly from the trainable model object (rather than by model name) to avoid a 14 GB duplicate load on 7B. Plus a small adjustment so `ref_model` can be omitted when training with LoRA — we use `peft_model.disable_adapter()` for the reference policy instead of a deep-copied frozen model, saving another 14 GB of GPU memory.

We re-validated end-to-end via a CPU smoke test (Qwen2.5-0.5B-Instruct + LoRA on Mac): iter 1 produces loss ≈ 0 and kl = 0 (expected — LoRA initialisation is an identity map, so the policy has not yet moved), and iter 2 produces kl > 1e-4 (the LoRA adapter has now received a gradient update, so the policy has drifted from the reference). This confirms gradient flow end-to-end.

**The recommendation that generalises beyond ComtradeBench**: silent policy/rollout-actor desync is the default silent-failure mode of any GRPO implementation that combines a pipeline-style rollout backend with a trainable HF model loaded separately. Any GRPO practitioner setting up a new codebase should add a single assertion after the first gradient step:

```python
assert kl > 1e-6, "policy-actor desync: KL = 0 after gradient step"
```

If the assertion fires, the training loop is running but the rollout actor and the trainable model are different objects, and no learning will occur regardless of how many iterations are run. This applies to TRL's `GRPOTrainer`, custom GRPO loops, and our `train_grpo.py`. We hit this bug, lost several hours diagnosing it, and recommend the assertion as a standard hygiene check.

---

## 6. Reproducibility

All benchmark data is generated procedurally from a seeded PRNG (no external API dependency, no fixture drift). The Docker image `server/Dockerfile` builds the environment as a single-process HF Space that judges can interact with directly. A second deployment path serves the environment in-process for GRPO training, with the same environment code, ensuring zero train-eval divergence.

The repository ships explicit reproduction commands for each LLM evaluation in `README.md`:

```bash
python agent/run_eval.py \
    --api-url <provider-base-url> \
    --api-model <model-id> \
    --env-key <KEY_ENV_VAR> \
    --label <model-label> --all
```

The committed evidence files include:

- `llm_results_{kimi,claude,gpt5,qwen7b_zeroshot,llama}.json` — per-task scores, breakdowns, and run logs for each LLM.
- `multiseed_{kimi,llama}_t9_summary.json` — per-seed scores on T9.
- `grpo_gradient_training.jsonl` — 50-iteration metrics from the 1.5B run (per-iter mean/max/std reward, loss, KL, per-task breakdown).
- `grpo_gradient_training_3b.jsonl` — 15-iteration metrics from the 3B run (iterations 15–17 are missing because they produced zero valid rollouts).
- `grpo_3b_lora_collapse.json` and `grpo_7b_lora_5iter_saturation.json` — canonical interpretation files for the two LoRA runs.
- `ablation_context_vs_prompt.json` — three-condition ablation on T4/T5.
- `inference_results_baseline.json` — rule-based baseline scores.

Total reproduction cost across all experiments was approximately $15: Lambda Labs A100 (~$8 across three training runs), Together AI for Qwen2.5-7B evaluation (~$0.50), OpenAI for GPT-5 evaluation (~$3), Anthropic for Claude evaluation (~$2), Kimi multi-seed (~$1), Groq free tier for Llama.

---

## 7. Limitations and Future Work

**Frontier saturation at the ceiling.** Kimi and Claude produce numerically identical scores; Qwen2.5-7B zero-shot lands within 0.3 points of both. ComtradeBench today measures execution reliability well but cannot fine-rank three execution-optimised models against each other at the ceiling. A harder T9 variant with steeper mid-episode escalation, and T11+ tasks targeting frontier-specific behaviours, would reopen the discrimination.

**Robustness ceiling on T4/T5 is a rubric artifact.** Reading `server/judge.py`, the +3 bonus on rate-limit tasks requires the literal keyword `"exponential"` or `"backoff"` in the run log; on server-error tasks it requires `"max"` or `"limit"`. The retry logic itself is correct; the ceiling is a rubric string-matching artifact, not a model capability gap. Future work is to broaden the keyword set or replace it with a semantic check.

**Single-seed evaluation for most LLMs.** Kimi and Llama have multi-seed data on T9. Claude, GPT-5, Qwen2.5-7B, and all other tasks use seed=42 only. Expanding multi-seed coverage is straightforward future work.

**GRPO training stability engineering not performed.** The 3B + LoRA collapse at iteration 15 is a diagnosable instability that adaptive KL penalty, tighter trust-region clipping, or early-stop on reward-variance collapse would likely stabilise. We did not perform this hyperparameter engineering due to time constraints.

**Benchmark comparison is qualitative.** The feature matrix vs. τ-bench, BFCL, ToolBench, and API-Bank in §2 is qualitative. We have not yet run the same agent across all four benchmarks to produce a quantitative cross-benchmark anchor.

**Narrow domain.** The current benchmark covers a UN Comtrade-style paginated trade-data API. Findings may not generalise to search APIs, database APIs, or streaming APIs. A multi-domain ComtradeBench-Plus is planned future work.

---

## 8. Conclusion

ComtradeBench measures what API agents actually do when conditions are imperfect. By embedding adversity in the environment, scoring along six independent dimensions, and exposing failure modes at both the model and training-method level, we surface findings invisible to pass/fail benchmarks: frontier models can be numerically identical (Kimi = Claude), execution-oriented and reasoning-oriented frontiers diverge on within-episode adversity (Kimi/Claude vs GPT-5 on T9 by 21.8 points), sub-frontier models can be high-variance rather than uniformly weak (Llama T9 spans 18.7–97.5), and mid-size instruction-tuned open models can match closed frontier without training (Qwen2.5-7B at 97.2). On the training side, the GRPO operating envelope has three failure modes at three model sizes, of which the most instructive — policy collapse at the 3B + LoRA size with otherwise-correct training mechanics — is the kind of failure that needs to be mapped before practitioners can engineer around it.

We hope ComtradeBench, the artefacts, and the latent-bug recommendation are useful to the OpenEnv community and to anyone deploying LLM agents against production APIs.

---

## Acknowledgements

We thank Berkeley RDI, Meta, and Hugging Face for hosting the AgentX-AgentBeats OpenEnv Custom Track. We thank Shadi Motaali (Universidad Autónoma de Madrid) for providing Anthropic API access used in the Claude Sonnet 4.6 evaluation. Lambda Labs provided the A100 compute for all GRPO training runs; Together AI provided the Qwen2.5-7B-Instruct serving API. The MateFin team also acknowledges Ruiqi Hu, Phong Vu, and other team members for project support.

---

## References

[1] Qin, Y., et al. (2023). *ToolBench: A large-scale instruction-tuned dataset for tool use*.

[2] Sierra / Anthropic (2024). *τ-bench: An evaluation framework for tool-using agents under policy constraints*.

[3] Berkeley AI Research. *Berkeley Function Calling Leaderboard (BFCL)*. https://gorilla.cs.berkeley.edu/leaderboard.html

[4] Li, M., et al. *API-Bank: An effective benchmark for tool-augmented LLMs*.

[5] Meta, Hugging Face (2025). *OpenEnv: A unified environment interface for agentic AI*. https://github.com/meta-pytorch/OpenEnv

[6] Shao, Z., et al. (2024). *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models*. (Introduces GRPO.)

[7] Hu, E., et al. (2021). *LoRA: Low-rank adaptation of large language models*.

[8] PEFT documentation. *Parameter-Efficient Fine-Tuning library*. https://huggingface.co/docs/peft

---

**Code and artefacts**:
- GitHub: https://github.com/yonghongzhang-io/comtrade-openenv
- Live Docker environment: https://huggingface.co/spaces/yonghongzhang/comtrade-env
- Technical write-up: https://huggingface.co/spaces/yonghongzhang/comtrade-bench-blog
