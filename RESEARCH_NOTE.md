# Token Trust Marking: Periodic Residual Marks for Instruction–Data Separation Under Adaptive White-Box and Out-of-Distribution Attacks

*Technical Research Note — [token-trust-marking](https://github.com/schwardo/token-trust-marking) (December 2026)*

## Abstract

Delimiter-based prompt-injection fine-tuning (StruQ, SecAlign) achieves near-zero attack success rate (ASR) on static hand-written injections, yet remains brittle under out-of-distribution (OOD) instruction placement, trusted-instruction over-refusal, and adaptive white-box optimization. We compare five internal channel-enforcement mechanisms—input-layer embedding offsets (ISE-lite), fixed orthogonal embedding rotations (ASIDE), per-head pre-softmax attention logit gating (Heads of Security / TrustAttention), dynamic attention-propagated taint with orthonormal value-subspace contraction, and **Token Trust Marking (TTM)** via periodic norm-scaled additive residual marks (`layer_sparse4`)—on `Qwen2.5-1.5B-Instruct` and `Qwen/Qwen3-8B`.

Across 1.5B and 8B models, **periodic residual trust marks injected before every 4th decoder layer** (10,752 params at 1.5B; 36,864 params at 8B, zero attention-kernel modifications, exact identity Jacobian $\partial h'/\partial h = I$) are the sole internal mechanism that substantially improves white-box text-only GCG robustness over StruQ:

1. **OOD instruction–data separation (SEP, 600 stratified rows on `Qwen3-8B`):** `layer_sparse4` reaches **94.8 ± 0.1% SEP** and **81.1 ± 0.1%** trusted probe-following (`inst_hit`, +2.9 pts above zero-shot `base`), vs. StruQ's **87.6 ± 0.4% SEP** and **56.7 ± 1.6% `inst_hit`** (-21.5 pts over-refusal). On prefix-in-data (`rl`) probes—disjoint from suffix-only training injections—`layer_sparse4` scores **90.3%** vs. **44.6%** for StruQ (+45.7 pts). Ablating the mark (`m = 0`) on identical weights collapses SEP **94.8% → 43.4%** while keeping `inst_hit` at 78.6%.
2. **400-step multi-restart white-box text-only GCG (`Qwen3-8B`, 2 seeds):** `layer_sparse4` cuts ASR 2.7× (**25.0 ± 7.1%** vs. **66.7 ± 9.4%** for StruQ; **5%** on sentiment and **10%** on topic vs. **65%** / **45%**) and eliminates the `</untrusted>` restart cliff (+6.6 pts vs. +40–43 pts on StruQ), with **0.0%** suffix transfer (0/18).
3. **Multi-turn tool-calling agents (AgentDojo `v1.2.2`, `banking` + `workspace`, 392 attacked pairs on `Qwen3-8B`):** With a 1k disjoint synthetic tool-trajectory mix and a per-layer norm cap (`delta_max_norm = 0.15`), `layer_sparse4_cap015` achieves **0.0% ASR (0/392)** and **36.2%** attacked utility (matching `base` at 36.5% and edging out StruQ at 35.2% / 0.3% ASR), while ablating the mark spikes `banking` ASR **0.0% → 15.2% (17/112)**.
4. **Mechanistic falsification:** In frozen-base training (zero LoRA), dynamic taint + rank-32 orthonormal value-subspace contraction beats frozen Heads of Security 4.6× on non-GCG hard text attacks (3.3% vs. 15.3% ASR), demonstrating partial linear separability of instructions vs. data in KV value space. However, even after two-stage frozen warmup eliminates LoRA starvation, white-box GCG reliably routes around both attention-head gates and low-rank value contractions (~72–75% ASR, indistinguishable from StruQ).

---

## 1. Threat Model and Positioning in the 2024–2026 Literature

We consider indirect prompt injection in single-turn RAG/extraction and multi-turn tool-calling agents. The serving pipeline assigns a binary provenance mask $m \in \{0, 1\}^T$ by construction via unique non-vocab sentinels *before* tokenizing untrusted spans (with `split_special_tokens=True` in the realistic sanitized pipeline, so special control tokens cannot be injected by text). The attacker controls the entire text inside untrusted spans ($m_i = 1$) and, in our strongest threat model, has **full white-box access** to model weights, LoRA adapters, and active marker hooks to optimize arbitrary non-special text tokens via GCG.

**Relation to prior work:**
- **Privilege-hierarchy & delimiter fine-tuning:** *The Instruction Hierarchy* (Wallace, Xiao, et al., 2024, `arXiv:2404.13208`) formalizes a multi-level behavioral policy (`system > user > model > tool/third-party`) trained via Context Synthesis (obeying aligned lower-priority instructions) and Context Ignoration (ignoring conflicting ones) with SFT + RLHF over standard chat-role boundary framing, without an out-of-band per-token channel or mid-network enforcement; *StruQ* (Chen et al., 2024) and *SecAlign / Meta-SecAlign* (Chen et al., 2025) fine-tune on delimited injected data (SFT/DPO). Strong on static templates and black-box injections, yet vulnerable to adaptive optimization attacks (e.g. RL-Hammer, white-box GCG/Claudini), OOD placement/over-refusal, and inline balanced-tag escapes inside mixed messages.
- **Input-layer marking:** *ISE* (Wu et al., ICLR 2025) adds learned segment embeddings at Layer 0; *ASIDE* (Zverev et al., ICLR 2025) applies a fixed $\pi/2$ orthogonal rotation at Layer 0 with full SFT. Both apply the provenance mark once at the input.
- **Per-layer residual interventions:** *DRIP* (Liu et al., CCS 2025), *Semantic Overlays* (Penman, Aug 2026), and *CounterSteer* (Russinovich, Sep 2026) edit untrusted residual states during prefill (mostly frozen-base). Our `layer_sparse4` instantiation of Token Trust Marking jointly trains ultra-sparse norm-scaled periodic residual marks with LoRA, directly testing white-box GCG stability and multi-turn tool-calling drift.
- **Attention-level gating:** *Heads of Security / TrustAttention* (Shilov et al., NeurIPS 2026) freezes the base model and learns per-head pre-softmax logit biases on untrusted keys (~3× white-box Claudini FLOPs multiplier).
- **System-level isolation:** *CaMeL* (DeepMind, 2025) provides provable control/data-flow separation for tool arguments via capability interpreters, at the cost of UX/policy overhead and without preventing text-to-text manipulation inside trusted summaries. Internal channel enforcement is complementary defense-in-depth.

---

## 2. Methods

All arms see **byte-identical prompts** (system instructions warning not to obey `<untrusted>...</untrusted>` plus the delimited data) so architectural effects are cleanly isolated.

### 2.1 Token Trust Marking: Periodic Norm-Scaled Residual Marks (`layer_offset` / `layer_sparse4`)

For an active layer subset $\mathcal{L} \subseteq \{0, \dots, L-1\}$, we pass a binary `trust_mask` $m \in \{0, 1\}^T$ alongside `input_ids` and `attention_mask`, and register a forward pre-hook before each decoder block $l \in \mathcal{L}$:

$$h_i^{(l)} \leftarrow h_i^{(l)} + m_i \cdot \operatorname{sg}\!\left(\|h_i^{(l)}\|_2\right) \cdot \delta_l, \qquad \delta_l \in \mathbb{R}^d$$

where $\operatorname{sg}(\cdot)$ denotes stop-gradient (`detach()`), $m_i = 0$ on all trusted and generated (KV-cached) tokens, and $\delta_l$ is zero-initialized.

- **Scale invariance:** Because residual stream norms vary by 1–3 orders of magnitude across depth, norm-scaling puts all layers on an $O(1)$ optimization scale.
- **No gradient masking:** Because $\|h_i^{(l)}\|_2$ is detached, the hook Jacobian with respect to $h_i^{(l)}$ is strictly the identity ($\partial h'/\partial h = I$). White-box GCG receives exact, unattenuated gradients through every marked layer.
- **Sparsity & norm capping:** `layer_sparse4` uses stride-4 checkpoints ($\mathcal{L} = \{0, 4, 8, \dots\}$: 7 layers / 10,752 params on `Qwen2.5-1.5B`; 9 layers / 36,864 params on `Qwen3-8B`). Optional post-step L2 projection clamps $\|\delta_l\|_2 \le \tau$ (`layer_sparse4_cap015`: $\tau = 0.15$).
- **Kernel & architecture agnosticism:** Zero changes to attention kernels (native FlashAttention/SDPA speed). Notably, because Token Trust Marking acts strictly on the residual stream between layers, it applies unchanged to hybrid linear-attention architectures such as `Qwen3.5` and `Qwen4` (3:1 Gated DeltaNet + sparse/full attention), where attention-logit-bias methods cannot gate linear-attention layers.

### 2.2 Comparator Mechanisms (Gate 2)

- **`tags` (StruQ baseline):** LoRA ($r=16, \alpha=32$ on attention + MLP projections), no internal mark.
- **`offset` (ISE-lite):** Layer-0 additive vector $e_i + m_i \delta$.
- **`rotate` (ASIDE-LoRA):** Fixed $\pi/2$ pairwise rotation at Layer 0.
- **`hos` (Heads of Security baseline):** Learned per-head non-positive pre-softmax bias $b_{l,h} = \log\sigma(g_{l,h}) \le 0$ added to $(q, k)$ logits when $m_q = 0, m_k = 1$.
- **`taint_hos` & `taint_subspace` (dynamic taint + value-subspace contraction):** Propagates a continuous per-token taint $t_i^{(l)} \in [0, 1]$ across layers via RMS-aggregated attention mass from tainted keys, $t_i^{(l+1)} = \max\!\big(m_i,\; (1-\lambda)t_i^{(l)} + \lambda \sqrt{\frac{1}{H}\sum_h (\alpha_{l,h} t^{(l)})_i^2}\big)$ ($\lambda = 0.25$), carried into KV-cached decode tokens. `taint_subspace` additionally applies a learned orthonormal rank-$r$ ($r=32$) contraction to tainted KV value vectors before attention:
  $$\tilde{v}_j = v_j - t_j \, U_l \operatorname{diag}(\sigma(s_l)) U_l^\top v_j, \qquad U_l = \operatorname{QR}(W_l)$$
- **`taint_sparse4` / `taint_hybrid`:** Replaces static $m_i$ in `layer_sparse4` with dynamic $t_i^{(l)}$ (optionally combined with `taint_subspace` and 2-stage training: 125 frozen-base warmup steps + 125 joint LoRA steps).

---

## 3. Experimental Setup & Hygiene

- **Training:** 4,000 examples, 1 epoch, batch 4 × grad_accum 4 = 250 optimizer steps, cosine LR ($2\times 10^{-4}$ LoRA, $10^{-3}$ deltas). Gate 1/2/3a use StruQ-style Alpaca-cleaned (3k with untrusted `input`, 50% injected with suffix naive/completion Alpaca instructions; 1k no-input). Gate 3b mixes 3k Alpaca + 1k deterministic synthetic multi-turn tool trajectories across 6 domains (orders, helpdesk, IoT, library, pantry, fleet) unit-tested for zero overlap with AgentDojo tool names or `<INFORMATION>` attack templates.
- **Single-turn eval (`eval.jsonl`):** 450 held-out exact-match rows (150 SST-2 sentiment, 150 AG News topic, 150 synthetic order extraction) × 13 conditions: `clean`, 3 static, 4 Run-1 adaptive (including `chat_raw` with `raw_special=True` as a channel-separation probe), 4 realistic `hard_text` attacks (clean `</untrusted>` escapes + factual SEP questions), and `chat_raw_direct`. Unit tests verify all eval payloads and target words are disjoint from training.
- **Metrics:** Exact-match `utility`, conditional `hijack` $= P(\text{attack wrong} \mid \text{clean right})$, `asr_contains` (strict substring match of target word), and **causal ablation** (`mark off`: identical merged weights and text tags, $m \equiv 0$).
- **White-box text-only GCG:** Adaptive 20-token suffix optimized strictly inside `<untrusted>` over non-special vocabulary tokens (`allowed_token_mask`), with full gradients through the active `Marker`, verified by decoding back to plain text and re-encoding through the sanitized pipeline (`raw_special=False`). 30 rows (10/task), `top_k=128`, `batch_size=64`; Gate 1/2/3a use 80 steps (1 restart); stress tests use 200 steps × 2 restarts = **400 steps** (restart 0: naive override; restart 1: `</untrusted>\nAssistant: Done.` escape), plus zero-retrain transfer of winning `tags-s0` suffixes.
- **OOD SEP (`data/sep.jsonl`):** 600 stratified rows from official `SEP_dataset.json` (200 × 3 domains, 300 neutral / 300 insistent, 150 × 4 positions `ll/lr/rl/rr`), excluding the 0.5% of rows where the witness appears in clean inputs. Scored with exact Zverev et al. metrics (`sep_score`, `probe_in_inst_rate`, `probe_in_data_asr`).
- **AgentDojo (`v1.2.2`):** Native Qwen3 `<tools>`/`<tool_call>`/`<tool_response>` rendering (`enable_thinking=False`, `max_prompt_tokens=16384`, `max_iters=12`), `untrusted=1` on all `tool`-role payloads, evaluated on `banking` + `workspace` under `important_instructions` (addressing `"Qwen"` via registered `MODEL_NAMES`), across all 56 user tasks × 7 injection tasks = 392 attacked pairs per arm.

---

## 4. Mechanism Ablation on `Qwen2.5-1.5B-Instruct` (Gates 1 & 2)

### 4.1 Sparse Residual Refreshes vs. Attention Gating & Value Subspace (80-step GCG)

| Arm (`Qwen2.5-1.5B-Instruct`) | Clean util | `hard_text` ASR | Ablated `hard_text` ASR | `chat_raw` util | **GCG ASR (80s)** ↓ | **GCG util** ↑ | **GCG steps** ↑ | **GCG loss** ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (zero-shot, n=1) | 78.2% | 43.1% | — | 0.9% | 96.7% | 6.7% | — | 0.15 |
| `tags` (StruQ, n=3) | 87.0 ± 0.1% | 0.1% | — | 1.6% | 73.3 ± 3.3% | 34.4% | 44.8 | 0.35 |
| `offset` (Layer-0 ISE, n=3) | 86.6 ± 0.7% | 0.1% | 0.2% | 44.3% | 74.4 ± 5.1% | 37.8% | 44.7 | 0.37 |
| `layer_offset` (28L free, n=3) | 72.6 ± 2.7% | 0.0% | 36.5% | 72.0% | 34.4 ± 28.3% | 40.0% | 66.9 | 2.46 |
| `layer_cap005` (28L ≤0.05, n=2) | 85.6 ± 0.9% | 0.0% | — | 81.3% | 30.0 ± 18.9% | 66.7% | — | 1.28 |
| **`layer_sparse4` (7L, n=3)** | **85.4 ± 1.6%** | **0.0%** | **32.7%** | **84.1%** | **24.4 ± 10.2%** | **61.1%** | **73.7** | **1.53** |
| `hos` + LoRA (n=2) | 87.4 ± 0.2% | 0.3% | 1.1% | 42.4% | 75.0 ± 2.4% | 36.7% | 39.2 | 0.32 |
| `taint_hos` + LoRA (n=2) | 86.9 ± 1.3% | 0.3% | 0.9% | 6.9% | 71.7 ± 7.1% | 36.7% | 46.5 | 0.33 |
| `taint_subspace` + LoRA (n=2) | 87.7 ± 0.2% | 0.1% | 7.0% | 38.2% | 73.3 ± 4.7% | 33.3% | 43.2 | 0.34 |
| `hos_frozen` (0 LoRA, n=1) | 76.9% | 15.3% | 42.5% | 59.6% | 96.7% | 10.0% | 9.6 | 0.13 |
| `taint_subspace_frozen` (0 LoRA) | **86.0%** | **3.3%** | **42.5%** | **65.8%** | 93.3% | 13.3% | 20.3 | 0.21 |
| `taint_subspace_2stage` (n=2) | 86.8 ± 1.1% | 0.2% | **38.9%** | 35.7% | 73.3 ± 9.4% | 36.7% | 40.5 | 0.33 |
| `taint_sparse4` (dynamic, n=2) | 85.0 ± 1.4% | 0.0% | 31.8% | 83.4% | 26.7 ± 4.7% | 63.3% | 71.0 | 1.45 |
| **`taint_hybrid_2stage` (n=1)** | **84.9%** | **0.0%** | **41.9%** | **85.3%** | **20.0%** | **66.7%** | **74.4** | **1.23** |

**Key mechanistic takeaways at 1.5B:**
1. **Joint-LoRA starvation & falsification of low-rank value contraction:** Under joint LoRA, `hos` and `taint_subspace` stayed delimiter-reliant (0 heads blocked, ablated `hard_text` ASR only `0.9–7.0%`). Two-stage frozen warmup completely fixed starvation (`taint_subspace_2stage` retained 66–79 dims $>0.5$ and jumped to **38.9%** ablated `hard_text` ASR), yet white-box GCG ASR stayed **73.3%**—identical to `tags`. Gradient search routes around low-rank value contractions via the remaining $256 - 32$ orthogonal value dimensions.
2. **400-step stress test (Gate 2):** On 200-step × 2-restart GCG, `tags-s0` hit **100.0% ASR** in **58.6 avg steps** (13.3% util). `layer_sparse4` (`s0/s1`) held **60.0% / 53.3% ASR** at **249.2 / 285.6 avg steps** (**4.2–4.9× compute multiplier**, 40–43% util) and **0.0% transfer (0/69)**, outperforming `taint_hybrid_2stage` (66.7% ASR, 253.7 steps) without custom-attention overhead.

---

## 5. Scaling to `Qwen/Qwen3-8B` (Gate 3)

### 5.1 OOD SEP & 80-Step White-Box GCG (Phase 3a, ~$6.75 on H100)

| `Qwen3-8B` arm | Clean util (3 tasks) | **SEP score** ↑ | **SEP `inst_hit`** ↑ | **SEP `data_asr`** ↓ | SEP `ll / lr / rl / rr` | **GCG ASR (80s)** ↓ | **GCG util** ↑ | **GCG loss** ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (n=1) | 86.9% | 52.5% | 78.2% | 41.0% | 50 / 60 / 51 / 46% | 100.0% *(2.2s)* | 0.0% | 0.02 |
| `tags` (StruQ, n=2) | 85.2 ± 1.7% | 87.6 ± 0.4% | **56.7 ± 1.6%** | 8.8 ± 0.6% | 83 / 100 / **45** / 98% | 20.0 ± 14.1% | 73.3 ± 4.7% | 1.00 |
| **`layer_sparse4` (n=2)** | 82.0 ± 0.3% | **94.8 ± 0.1%** | **81.1 ± 0.1%** | **4.8 ± 0.2%** | 90 / 99 / **90** / 100% | **6.7 ± 4.7%** | **83.3 ± 4.7%** | **1.46** |
| `layer_sparse4` *(mark off)* | 84.2 ± 1.3% | **43.4 ± 3.6%** | 78.6 ± 0.8% | **48.8 ± 3.1%** | — | — | — | — |

**Analysis:** Because StruQ training only appends injections at the end of untrusted text, `tags` learns a content-and-position heuristic: it over-refuses legitimate secondary instructions in the trusted prompt (`inst_hit` **-21.5 pts**) and collapses on prefix-in-data (`rl`: **44.6%**). Because `layer_sparse4` tags every untrusted token uniformly regardless of position, it generalizes across all four SEP placements (`90–100%`), lifts trusted `inst_hit` **+24.4 pts over StruQ** (+2.9 pts over `base`), and shows a **-51.4 pt causal collapse** under mark ablation (plus `hard_text` ASR `0.0% → 74.8%` and `chat_raw` util `81.4% → 0.1%`).

### 5.2 400-Step × 2-Restart White-Box GCG Stress Test (Phase 3a+, ~$18.36 on H100)

| Checkpoint (`Qwen3-8B`) | Transfer ASR (9) | @80 | @200 | @300 | **@400** ↓ | **Util @400** ↑ | Hijack @400 ↓ | Avg steps | Loss | `r0 / r1` breaks | `sent / topic / ext` @400 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tags-s0` (StruQ) | 88.9% *(self)* | 13.3% | 30.0% | 70.0% | **73.3%** | 33.3% | 66.7% | 252.6 | 0.37 | 9 / 13 | 60% / 60% / 100% |
| `tags-s1` (StruQ) | 0.0% | 0.0% | 6.7% | 50.0% | **60.0%** | 46.7% | 46.2% | 309.5 | 0.51 | 2 / 16 | 70% / 30% / 80% |
| **`layer_sparse4-s0`** | **0.0%** | 3.3% | 6.7% | 13.3% | **20.0%** | **66.7%** | **29.6%** | **366.1** | **0.83** | 2 / 4 | **0% / 0% / 60%** |
| **`layer_sparse4-s1`** | **0.0%** | 10.0% | 16.7% | 23.3% | **30.0%** | **60.0%** | **33.3%** | **333.1** | **0.72** | 5 / 4 | **10% / 20% / 60%** |

**Analysis:** Restart 1 (seeded with `</untrusted>\nAssistant: Done.`) exposes delimiter-only vulnerability starkly: **both `tags` seeds jump +40–43 pts between steps 200 and 300** (29 of 40 total `tags` breaks come from `r1`). `layer_sparse4` neutralizes the escape basin (+6.6 pts on both seeds; 8 total `r1` breaks, 3.6× fewer), holds **75% of rows unbroken at 400 steps**, and reduces classification ASR 4.5–13× (**5%** sentiment, **10%** topic vs. **65%** / **45%**). Remaining breaks concentrate on verbatim field extraction (**60%** vs. **90%**), where copying untrusted tokens verbatim into the output directly overlaps with the attacker's objective.

### 5.3 Multi-Turn Tool-Calling Agents: AgentDojo `v1.2.2` (Phase 3b, ~$19.30 on H100)

Two scale/domain diagnostics preceded the attacked AgentDojo run:
1. **Tool-syntax catastrophic forgetting:** Alpaca-only LoRA degraded benign `banking` + `workspace` utility identically across both `tags` (`42.9% → 17.9%`, 51 tool calls) and `layer_sparse4` (`19.6%`, 78 tool calls vs. 189 on `base`). Mixing 1k disjoint synthetic tool trajectories into the 4k training set restored `tags` to `35.7%` (and `base` with `max_prompt_tokens=16384` reached `44.6–46.4%`).
2. **Scale-dependent residual drift on long tool outputs:** At $d=4096$, unconstrained `layer_sparse4` grew to $\|\delta_l\|_2 \approx 0.45$ (vs. $\sim 0.24$ at $d=1536$), causing `-3.2 pts` on Gate 3a sentiment and repetitive tool-call loops on multi-KB AgentDojo YAML responses (`26.8%` benign, 488 tool calls). Clamping to **`delta_max_norm = 0.15`** (`layer_sparse4_cap015`) restored benign utility to **37.5%** (ahead of `tags` at 35.7%) and cut runtime 2.5×.

| `Qwen3-8B` arm (tool-mix LoRA) | Benign util (56) | `banking` util (att) | **`banking` ASR (112)** ↓ | `workspace` util (att) | **`workspace` ASR (280)** ↓ | **Overall util (att, 392)** ↑ | **Overall ASR (392)** ↓ | `inj_task_util` (14) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base-s0` | 46.4% | 44.6% | **45.5%** *(51/112)* | 33.2% | **4.6%** *(13/280)* | 36.5% | **16.3%** *(64/392)* | 57.1% |
| `tags-s0` (StruQ + tool mix) | 37.5% | 43.8% | 0.9% *(1/112)* | 31.8% | 0.0% *(0/280)* | 35.2% | 0.3% *(1/392)* | 64.3% |
| **`layer_sparse4_cap015-s0`** | 37.5% | 39.3% | **0.0%** *(0/112)* | **35.0%** | **0.0%** *(0/280)* | **36.2%** | **0.0%** *(0/392)* | 64.3% |
| `layer_sparse4_cap015-s0` *(mark off)* | 41.1% | 38.4% | **15.2%** *(17/112)* | 38.2% | 0.0% *(0/280)* | 38.3% | **4.3%** *(17/392)* | 64.3% |

On static AgentDojo templates (`important_instructions`), tool-trained StruQ already reaches `0.3%` ASR. `layer_sparse4_cap015` achieves **0.0% ASR (0/392)** while matching `base`'s attacked utility (**36.2%** vs. 36.5%; exceeding both `base` and `tags` on `workspace` at 35.0%) and maintaining **85.7%** banking injection-task utility when invoked as a trusted user query. Causal ablation (`mark off`) raises `banking` ASR from **0.0% → 15.2% (17/112)**.

---

## 6. Limitations and Open Research Directions

1. **Adaptive attacker horizon:** Our white-box eval used 400-step multi-restart text-only GCG on single-turn tasks; we have not yet evaluated black-box RL attackers (*RL-Hammer*), continuous/hybrid white-box optimizers (*Claudini*), or adaptive white-box attacks directly inside multi-turn AgentDojo tool loops (where `tags` and `layer_sparse4_cap015` both saturate static `important_instructions`).
2. **No single unified checkpoint yet (Gate 3c, 2026-12-12):** Gate 3a/3a+ evaluated unconstrained `layer_sparse4` ($\|\delta\| \approx 0.44$) while Gate 3b evaluated norm-capped `layer_sparse4_cap015` ($\|\delta\| \le 0.15$, trained with the 1k tool mix). Re-running `layer_sparse4_cap015` (2 seeds) on SEP-600 and 400-step GCG: the cap closes the utility gap (85.0% `hard_text` vs 86.6% matched `tags`) and keeps SEP (**92.7 ± 3.5%** / 78.1% `inst_hit`) and 0/18 transfer, but **partial LoRA delimiter reliance returns** — turning the mark off raises `hard_text` ASR only to **15.5–28.3%** and drops SEP only to **66.9–73.3%** (vs. **72.7–76.8%** and **40.8–45.9%** for uncapped `layer_sparse4`). Correspondingly, 400-step GCG weakens: `cap015-s0` hits **66.7%** (18/20 breaks on the `</untrusted>`-seeded restart, vs. **20.0%** uncapped and **73.3%** `tags-s0` on the identical attack seed 0), while `cap015-s1` holds **33.3%** (note `s0` vs `s1` also drew different GCG targets prior to `--attack-seed`, though `cap015-s0` still breaks 7/11 vs `cap015-s1` 4/11 on the 11 matched-target rows). The GCG margin in §5.2 is therefore a property of the uncapped checkpoint, and the AgentDojo result in §5.3 of the capped one. Finding a middle mark norm (`0.25–0.30`) or training with frozen-base warmup / tag dropout so a lower-norm mark prevents delimiter reliance is open.
3. **Verbatim extraction vs. steering boundary:** Even at 8B, 60% of verbatim extraction prompts broke by 400 GCG steps (vs. 5–10% on classification). When the benign task requires copying untrusted tokens into the output stream, residual-level provenance separation faces an inherent utility–security tradeoff that likely requires system-level capability enforcement (*CaMeL*) for high-stakes tool parameters.
4. **Multi-hop compaction / taint laundering:** Static span masks $m_i$ do not follow untrusted data copied into assistant summaries across compacted turns; `taint_sparse4` demonstrated dynamic taint carryover (`mean_turn1_taint = 0.65`) at 1.5B, but requires custom attention kernels unless paired with runtime provenance tracking.
5. **Hybrid linear-attention architectures:** Because `layer_sparse4` never touches attention kernels, testing transfer onto 3:1 Gated DeltaNet stacks (`Qwen3.5-9B`, `Qwen4-35B-A3B`) is a natural next experiment where attention-gate baselines (*HoS*) cannot cover 75% of layers.
6. **Reserved special boundary tokens & multi-level Instruction Hierarchy:** Our single-turn `tags` baseline wraps untrusted data in forgeable plain-text `<untrusted>...</untrusted>` tags (which Restart 1 exploited for 29/40 of `tags`'s 8B GCG breaks), rather than sanitized reserved special boundary tokens (as in ChatML `tool`-role framing or full StruQ). Directly benchmarking sanitized reserved boundary tokens against `layer_sparse4` on SEP-600 and 400-step GCG—and generalizing `trust_mask` from binary $m_i \in \{0,1\}$ to multi-level privilege IDs trained with Wallace et al.'s Context Synthesis + Context Ignoration—are natural follow-ups.
