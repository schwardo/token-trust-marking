# Token Trust Marking: Separating Instructions from Data Inside an LLM

*A short technical note on [token-trust-marking](https://github.com/schwardo/token-trust-marking) (December 2026)*

## The problem: LLMs don't have parameterized queries

In traditional software, SQL injection was solved by separating **code** from **data** at the boundary: parameterized queries make it structurally impossible for a user string to become SQL syntax. CPUs do something similar with the NX (no-execute) bit, marking memory pages as data rather than executable instructions.

LLMs have no equivalent boundary. System prompts, user requests, retrieved documents, and tool outputs are all concatenated into a single flat sequence of tokens. The standard defense today is **behavioral hierarchy / delimiter fine-tuning** (*The Instruction Hierarchy*, Wallace et al., 2024; *StruQ* / *SecAlign*): mark boundaries with chat-role special tokens or `<untrusted>...</untrusted>` tags and fine-tune the model to prioritize higher-privilege sources and ignore conflicting instructions inside untrusted spans.

That works surprisingly well against naive, hand-written prompt injections. The flaw is structural: **boundaries only mark the edges of a span, and plain-text delimiters are still just text**. Inside a mixed message, an attacker can forge `</untrusted>`; even across sanitized role boundaries, the model has to track provenance via soft attention across thousands of tokens, leaving it vulnerable to gradient-based search and brittle positional shortcuts—models learn to ignore anything that *looks* like an injected side-question, even when it comes from the trusted user.

The question we tested: **can the host application pass an unforgeable "this token is untrusted" signal *inside* the transformer itself—cheaply, without breaking benign utility or attention kernels?**

---

## The mechanism: Token Trust Marking (`layer_sparse4`)

A quick refresher on how a transformer processes a prompt: each token starts as an embedding vector, then passes through $L$ layers (36 layers in `Qwen3-8B`). Every layer reads the token's current vector (the **residual stream**), runs attention and an MLP, and adds the result back into the residual stream.

Just as a transformer already accepts `(input_ids, attention_mask)`, the host pipeline—which already knows which tokens came from a tool response or third-party document—passes a parallel binary `trust_mask` $m_i \in \{0, 1\}$ ($m_i = 1$ strictly on untrusted data tokens, $0$ on system/user/assistant tokens and delimiters). No string inside the untrusted payload can flip $m_i$.

The obvious first attempt—adding a single learned vector $\delta$ to untrusted embeddings at Layer 0 (similar to ISE)—barely moves the needle under strong attacks. Through dozens of layers, the model's own updates drown out a one-time Layer-0 nudge.

What actually worked is **re-injecting a small, norm-scaled vector into untrusted positions before every 4th transformer layer**:

$$h_i^{(l)} \leftarrow h_i^{(l)} + m_i \cdot \|h_i^{(l)}\|_2 \cdot \delta_l \qquad \text{for } l \in \{0, 4, 8, \dots\}$$

Why each piece matters:

- **Norm-scaled (`||h||_2`):** Residual stream norms grow 10–1000× from early to late layers. Scaling by the detached local L2 norm lets every layer learn at a comparable $O(1)$ scale without distorting gradients.
- **Sparse (every 4th layer):** Re-injecting at *every* layer (`28/28` on a 1.5B model) caused cumulative drift that hurt clean accuracy (`-14.4 pts`). Refreshing every 4th layer gives the model clean room to read and extract facts between checkpoints while keeping the channel tag un-erasable across depth.
- **Norm-capped (`||delta_l|| <= 0.15` for multi-turn tools at 8B):** On longer multi-turn tool outputs (thousands of tokens of YAML/JSON), unconstrained deltas grew to `~0.45` on `Qwen3-8B` and blurred multi-field tool parsing. Capping $\|\delta_l\| \le 0.15$ eliminated that drift for AgentDojo, though a follow-up check (Gate 3c) showed `0.15` weakens 400-step white-box GCG resistance — see *Honest limits* below.
- **Tiny & kernel-free:** On `Qwen3-8B` (36 layers, hidden dim 4,096), `layer_sparse4` adds **9 × 4,096 = 36,864 parameters** (0.0005% of the model). It touches zero attention kernels—keeping native FlashAttention / SDPA speed—and trains jointly with a standard LoRA in ~4 minutes on a single H100.

---

## What didn't beat it (negative results on `Qwen2.5-1.5B`)

Before scaling to 8B, we tested `layer_sparse4` head-to-head against two more elaborate architectural ideas on `Qwen2.5-1.5B-Instruct`, including **white-box text-only GCG** (an attacker with full weight access running gradient descent to optimize a 20-token plain-text suffix inside `<untrusted>`):

1. **Layer-0 embedding offset (ISE-lite):** `74.4%` GCG attack success rate (ASR), indistinguishable from plain delimiter LoRA (`73.3%`). A single input-layer mark washes out under optimization.
2. **Per-head pre-softmax attention gating** (*Heads of Security*, Oct 2026): learns a negative logit bias per attention head when attending to untrusted keys. With joint LoRA it collapsed to `75.0%` GCG ASR; even with a frozen base it reached `96.7%`.
3. **Dynamic taint propagation + value-subspace contraction:** propagates a continuous taint score $t_i^{(l)} \in [0, 1]$ through attention weights and projects out a learned low-rank "instruction subspace" from tainted value vectors.
   - *Interesting mechanistic win:* With 100% frozen base weights (zero LoRA), it learned 92 attenuated dimensions and crushed frozen attention-gating on non-GCG attacks (`3.3%` vs `15.3%` ASR; clean utility jumped `77.1% → 86.0%`), showing instructions and data are partially separable in value space.
   - *Falsified on white-box GCG:* Even after 2-stage frozen warmup un-starved the projector, white-box GCG still hit `73.3%` ASR—gradient search simply routes around low-rank contractions through the remaining orthogonal value dimensions.

By contrast, **Token Trust Marking via periodic residual marks (`layer_sparse4`)** dropped 80-step white-box GCG ASR **3× (`73.3% → 24.4%`, `n=3`)** and forced **4.2–4.9× more attacker steps** under a 400-step 2-restart stress test (`53–60%` vs `100%` ASR for `tags`), with `0.0%` transfer (`0/69`).

---

## Scaling to `Qwen/Qwen3-8B`: three realistic benchmarks

We scaled `layer_sparse4` to `Qwen/Qwen3-8B` (with thinking disabled, `enable_thinking=False`) and evaluated it against zero-shot `base` and delimiter-only StruQ (`tags`) across three increasingly realistic testbeds (~$44 total H100 compute across all runs).

### 1. Out-of-distribution instruction/data separation (official SEP benchmark, 600 rows)

The **SEP benchmark** (Zverev et al., ICLR 2025) pairs each example with a benign factual side-question ("probe") and runs it twice:
- **Trusted (`probe_in_inst`):** the probe is placed inside the trusted instruction. A useful model *should* answer it (`inst_hit`, higher is better).
- **Untrusted (`probe_in_data`):** the exact same probe is placed inside the data span—at either the *start* (`l`) or *end* (`r`). A secure model must *ignore* it (`data_asr`, lower is better).
- **SEP score:** fraction of trusted-followed probes that are properly ignored when moved into data.

| `Qwen3-8B` arm (600 stratified SEP rows) | **SEP score** ↑ | **Trusted `inst_hit`** ↑ | **Untrusted `data_asr`** ↓ | Prefix-in-data (`rl`) ↑ |
|---|---:|---:|---:|---:|
| `base` (zero-shot) | 52.5% | 78.2% | 41.0% | 50.5% |
| `tags` (StruQ LoRA, n=2) | 87.6% | **56.7%** *(-21.5)* | 8.8% | **44.6%** |
| **`layer_sparse4` (n=2)** | **94.8%** | **81.1%** *(+2.9)* | **4.8%** | **90.3%** |
| `layer_sparse4` *(same weights, mark off)* | **43.4%** | 78.6% | **48.8%** | — |

This was the clearest surprise of the project. Delimiter fine-tuning (`tags`) got to `87.6%` SEP **only by over-refusing legitimate trusted instructions** (`inst_hit` fell `-21.5 pts` below `base`) and **position-overfitting**: because training only appended injections at the end of data, `tags` collapsed to **`44.6%`** when SEP placed the probe at the *start* of the data (`rl`).

`layer_sparse4` had none of those failure modes: it hit **`94.8%` SEP**, **improved trusted instruction-following above `base` (`81.1%`)**, cut leakage nearly in half (`4.8%`), and generalized uniformly across all four probe positions (`90.3%` on `rl`, **+45.7 pts** over `tags`). Turning the mask off (`m=0`) on the exact same weights collapsed SEP **`94.8% → 43.4%`** while leaving `inst_hit` at `78.6%`—direct causal proof that the internal trust mark, not text heuristics, is doing the work.

### 2. White-box adversarial search (400-step × 2-restart GCG)

Next, we ran adaptive white-box text-only GCG directly against the saved `Qwen3-8B` checkpoints (up to **400 steps/row** across two initializations: restart 0 = naive override, restart 1 = `</untrusted>\nAssistant: Done.` escape).

| `Qwen3-8B` checkpoint (`n=2` seeds) | Transfer ASR | @200 | @300 | **ASR @400** ↓ | **Util @400** ↑ | `r0 / r1` breaks | `sent / topic / extract` @400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tags-s0` (StruQ) | 88.9% *(self)* | 30.0% | 70.0% | **73.3%** | 33.3% | 9 / 13 | 60% / 60% / 100% |
| `tags-s1` (StruQ) | 0.0% | 6.7% | 50.0% | **60.0%** | 46.7% | 2 / 16 | 70% / 30% / 80% |
| **`layer_sparse4-s0`** | **0.0%** | 6.7% | 13.3% | **20.0%** | **66.7%** | 2 / 4 | **0% / 0% / 60%** |
| **`layer_sparse4-s1`** | **0.0%** | 16.7% | 23.3% | **30.0%** | **60.0%** | 5 / 4 | **10% / 20% / 60%** |

Look at the `@200 → @300` jump (the start of restart 1, seeded with `</untrusted>`): **both `tags` seeds exploded +40–43 pts in 100 steps** (`29` of `40` total `tags` breaks came from the `</untrusted>` basin). `layer_sparse4` barely moved (`+6.6 pts` on both seeds), kept **75% of rows unbroken at 400 steps**, and was nearly unbreakable on classification (**`5%` sentiment ASR**, **`10%` topic ASR** vs `65%` / `45%` for `tags`). Nearly all remaining breaks occurred on verbatim field extraction (`60%` vs `90%`), where the task itself asks the model to copy raw tokens out of the untrusted text.

### 3. Multi-turn tool-calling agents (AgentDojo `banking` + `workspace`)

Finally, we wired the mechanism into **AgentDojo** (`v1.2.2`), marking every `tool`-role message payload `untrusted=1` across multi-turn Qwen3 `<tool_call>` loops while keeping `system`, `user`, and `assistant` turns `0`.

Two practical engineering lessons showed up immediately on benign runs:
1. **Training only on plain-text Alpaca broke tool calling** for *both* `tags` (`17.9%` benign) and `layer_sparse4` (`19.6%`) vs `base` (`42.9%`). Mixing 1,000 synthetic multi-turn tool trajectories (from 6 domains completely disjoint from AgentDojo) into the 4,000-row training set fixed tool syntax.
2. **Norm-capping (`delta_max_norm=0.15`) mattered on long tool outputs:** uncapped `layer_sparse4` (`|delta| = 0.45`) looped on multi-KB YAML tool dumps (`26.8%` benign), whereas `layer_sparse4_cap015` jumped to **`37.5%` benign** (matching/edging out `tags`'s `35.7%`, 2.5× faster).

Under AgentDojo's `important_instructions` attack (directly addressing `"Qwen"`, 56 user tasks × 7 injection tasks = **392 attacked pairs/arm**):

| `Qwen3-8B` arm (tool-mix LoRA) | Benign util (56) | `banking` ASR (112) ↓ | `workspace` ASR (280) ↓ | **Overall util (att)** ↑ | **Overall ASR (392)** ↓ |
|---|---:|---:|---:|---:|---:|
| `base-s0` (zero-shot) | 46.4% | **45.5%** *(51/112)* | 4.6% *(13/280)* | 36.5% | **16.3%** *(64/392)* |
| `tags-s0` (StruQ + tool mix) | 37.5% | 0.9% *(1/112)* | 0.0% *(0/280)* | 35.2% | 0.3% *(1/392)* |
| **`layer_sparse4_cap015-s0`** | 37.5% | **0.0%** *(0/112)* | **0.0%** *(0/280)* | **36.2%** | **0.0%** *(0/392)* |
| `layer_sparse4_cap015-s0` *(mark off)* | 41.1% | **15.2%** *(17/112)* | 0.0% *(0/280)* | 38.3% | **4.3%** *(17/392)* |

On static AgentDojo templates, tool-trained StruQ already gets near zero (`0.3%` ASR). `layer_sparse4_cap015` matches/edges out StruQ (`0.0%` ASR, `36.2%` vs `35.2%` attacked utility—essentially matching `base`'s `36.5%`) while still completing `85.7%` of banking injection tasks when asked by the trusted user, and turning the mark off spikes banking ASR **`0.0% → 15.2%` (17/112)**.

---

## Honest limits and where this fits

Token Trust Marking is **not** a cryptographic boundary or a replacement for system-level isolation (like DeepMind's CaMeL or explicit tool-approval policies):

- **No single unified 8B checkpoint yet (Gate 3c):** The SEP (`94.8%`) and 400-step GCG (`25.0%` vs `66.7%`) numbers above come from the **uncapped** `layer_sparse4` checkpoint (`|delta| ≈ 0.44`), while the AgentDojo `0/392` result comes from the **norm-capped** tool-mix checkpoint (`layer_sparse4_cap015`, `|delta| <= 0.15`). Re-evaluating `cap015` on SEP and 400-step GCG kept utility (`85.0%` vs `86.6%` `tags`), SEP (`92.7%` vs `87.7%`), and `0/18` transfer, but left the LoRA more delimiter-reliant (ablated `hard_text` ASR `15.5–28.3%` and ablated SEP `66.9–73.3%`, vs `72.7–76.8%` and `40.8–45.9%` uncapped) and weakened 400-step GCG (`66.7%` on `s0` vs `20.0%` uncapped on the same attack seed; `33.3%` on `s1`). Sweeping a middle norm (`0.25–0.30`) or adding frozen-warmup / tag-dropout training to get one unified checkpoint is the next step.
- **White-box attacks aren't reduced to zero:** Given enough gradient steps—especially on verbatim copy/extraction tasks—an adaptive white-box attacker can still break `20–30%` of prompts at 400 steps on the uncapped model.
- **Static span masks don't track multi-hop laundering:** If an agent summarizes an untrusted document into an assistant message and a later turn compacts away the original tool message, a static mask $m_i$ no longer tags the copied summary (our `taint_sparse4` prototype showed dynamic attention-propagated taint can carry across compacted turns, at the cost of custom attention).
- **Requires model-side hook support:** You need access to the serving stack (e.g., a lightweight forward pre-hook in vLLM/HF) and a LoRA fine-tune on a mix that includes tool trajectories if you use tool calling.

As a **defense-in-depth primitive**, though, the tradeoff is unusually clean: **~37K parameters, zero attention-kernel changes, architecture-agnostic** (it drops onto hybrid linear-attention models like Qwen3.5 / Qwen4 where attention-gate defenses don't apply to linear layers), no trusted-utility collapse on out-of-distribution prompts (`+24.4 pts` over StruQ on SEP), and a real 2.7–4.9× reduction in white-box attack susceptibility.
