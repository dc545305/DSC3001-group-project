# FP4 Mixed-Precision Rounding Strategy

This document describes the simulated FP4 (E2M1) mixed-precision weight rounding algorithm implemented in this repository, including its mathematical formulation, selection strategies, layer/projection exclusion variants, storage packing format, and the relevant source files.

> **Scope note:** Only the FP4 rounding mechanism is covered here; AWQ and GPTQ baselines are omitted. FP4 weights are packed on disk to verify round-trip serialization and measure storage size, then dequantized back to `float16` for inference (no native FP4 compute kernels are used).

---

## 1. Repository Files Involved in FP4 Rounding

| File | Role |
| :--- | :--- |
| [`config/benchmark.yaml`](config/benchmark.yaml) | Defines `fp4` parameters: `group_size: 64`, `chunk_size: 1048576`, `random_seed: 42`, sweep percentages (`start_percent: 1`, `step_percent: 5`, `end_percent: 100`), and enabled selection modes per variant under `fp4.methods`. |
| [`src/config.py`](src/config.py) | Loads and validates `config/benchmark.yaml` (e.g., ensures `fp4.chunk_size` is a multiple of `fp4.group_size` and sweep percentages lie in $[1, 100]$). |
| [`src/benchmark_core.py`](src/benchmark_core.py) | Core rounding and checkpointing implementation: `decoder_linear_weights`, `weight_chunks`, `fp4_round`, `selected_weight_count`, `random_rounding_mask`, `simulate_fp4`, `pack_fp4_chunk`, `unpack_fp4_chunk`, `save_packed_checkpoint`, `load_packed_checkpoint`, and `verify_reloaded_checkpoint`. |
| [`src/fp4_runner.py`](src/fp4_runner.py) | Shared sweep orchestration (`run_fp4_suite`): resolves eligible weights (`_decoder_entries`, `_eligible_entries`), computes sweep targets (`_sweep_percentages`, `_sweep_targets`), runs `simulate_fp4`, verifies checkpoint reload, and invokes evaluation. |
| [`scripts/fp4_random_rounding.py`](scripts/fp4_random_rounding.py) | Entry point calling `run_fp4_suite("random")`. |
| [`scripts/fp4_selective_rounding.py`](scripts/fp4_selective_rounding.py) | Entry point calling `run_fp4_suite("selective")`. |
| [`scripts/fp4_exclude_boundary.py`](scripts/fp4_exclude_boundary.py) | Entry point calling `run_fp4_suite("exclude_boundary")`. |
| [`scripts/fp4_exclude_projections.py`](scripts/fp4_exclude_projections.py) | Entry point calling `run_fp4_suite("exclude_projections")`. |
| [`scripts/pipeline.py`](scripts/pipeline.py) | Top-level pipeline script importing and invoking the four FP4 entry points (`fp4_random`, `fp4_exclude_boundary`, `fp4_exclude_projections`, `fp4_selective`). |

---

## 2. Algorithm Overview

At each sweep percentage, the algorithm takes the FP16 model on CUDA and performs **partial (mixed-precision) FP4 rounding** across an eligible subset of decoder linear weights:

1. **Identify eligible weights** (`_decoder_entries` and `_eligible_entries` in `src/fp4_runner.py`).
2. **Compute the target number of weights $T$ to round** for the current sweep percentage (`_sweep_targets`).
3. **Quantize candidate values group-wise (`fp4_round`)** by flattening each tensor into chunks of $C = 1\,048\,576$ elements and groups of $G = 64$ elements, snapping every weight to its nearest scaled FP4 E2M1 level in `float16`, and measuring its absolute rounding error.
4. **Select $T$ weights to round (`simulate_fp4`)** using either:
   - **`lowest_error` (Selective Rounding):** pick the $T$ weights with the smallest absolute rounding error globally across all eligible tensors.
   - **`random` (Random Rounding):** sample a uniform random subset of exact size $T$ without replacement across chunks via hypergeometric sampling.
5. **Apply mixed-precision update:** replace only the selected weights with their FP4-rounded values; keep all unselected weights in their original FP16 precision.
6. **Pack, reload, and verify:** serialize the mixed-precision model (`fp4_weights.bin`, `other_weights.safetensors`, `fp4_manifest.json`), reload and dequantize it back into `float16`, verify bit-exact equality against the in-memory modified model, and run evaluation.

---

## 3. Mathematical Model

### 3.1. Group-Wise FP4 (E2M1) Quantization (`fp4_round`)

Let an eligible weight tensor $W$ be flattened row-major into a 1D vector and partitioned into contiguous chunks of at most $C = \text{FP4\_CHUNK\_SIZE} = 1\,048\,576$ elements (with $C \bmod G = 0$). A chunk $\mathbf{w} \in \mathbb{R}^n$ is zero-padded at the tail by $p = (-n) \bmod G$ elements and reshaped into $M = \lceil n / G \rceil$ groups of size $G = \text{FP4\_GROUP\_SIZE} = 64$:

$$\mathbf{w}_g = (w_{g,1}, w_{g,2}, \dots, w_{g,G}), \qquad g \in \{1, \dots, M\}$$

For each group $g$, an unsigned `float32` scale $s_g$ maps the group's maximum magnitude to the largest E2M1 magnitude ($6.0$), with a fallback to $1.0$ for all-zero groups:

$$s_g = \begin{cases} \dfrac{\max_{j=1}^{G} |w_{g,j}|}{6.0}, & \text{if } \max_{j=1}^{G} |w_{g,j}| > 0 \\ 1.0, & \text{otherwise} \end{cases}$$

The 4-bit FP4 E2M1 format uses 1 sign bit and 3 magnitude bits corresponding to the 8 magnitude levels $\mathcal{L}$ and their 7 decision midpoints $\mathcal{M}$:

$$\mathcal{L} = [0.0,\ 0.5,\ 1.0,\ 1.5,\ 2.0,\ 3.0,\ 4.0,\ 6.0]$$

$$\mathcal{M} = [0.25,\ 0.75,\ 1.25,\ 1.75,\ 2.5,\ 3.5,\ 5.0]$$

Each element's normalized magnitude $r_{g,j} = |w_{g,j}| / s_g$ is mapped to the nearest level index $k_{g,j} \in \{0, 1, \dots, 7\}$ via `torch.bucketize(..., midpoints)` (with `right=False`, so exact midpoint ties round to the lower index):

$$k_{g,j} = \sum_{m \in \mathcal{M}} \mathbb{I}(r_{g,j} > m)$$

The candidate dequantized weight $\hat{w}_{g,j}$ (cast to `torch.float16`) and its `float32` absolute rounding error $e_{g,j}$ are:

$$\hat{w}_{g,j} = \operatorname{fp16}\!\Big(\operatorname{sign}(w_{g,j}) \cdot \mathcal{L}[k_{g,j}] \cdot s_g\Big)$$

$$e_{g,j} = \big|\operatorname{fp32}(w_{g,j}) - \operatorname{fp32}(\hat{w}_{g,j})\big|$$

### 3.2. Mixed-Precision Selection & Update (`simulate_fp4`)

Let $\mathcal{I} = \{1, \dots, N_{\text{elig}}\}$ index all eligible scalar weights across all eligible tensors, and let $T \in \{1, \dots, N_{\text{elig}}\}$ be the target number of rounded weights. Define a binary selection mask $m_i \in \{0, 1\}$ satisfying $\sum_{i=1}^{N_{\text{elig}}} m_i = T$. The final weight value is:

$$w_i^{\text{out}} = \begin{cases} \hat{w}_i, & \text{if } m_i = 1 \\ w_i, & \text{if } m_i = 0 \end{cases}$$

Nothing is pruned or zeroed out: weights not selected ($m_i = 0$) retain their original FP16 value $w_i$.

#### Strategy A: `lowest_error` (Global Error-Threshold Selection)
This is a two-pass **model-global** selection (not per-tensor and not per-channel):

1. **Pass 1 (Global threshold):** Concatenate all per-weight errors $\{e_i\}_{i=1}^{N_{\text{elig}}}$ into a single vector and compute the $T$-th order statistic (`torch.kthvalue`):
   $$\tau = e_{(T)}, \qquad e_{(1)} \le e_{(2)} \le \dots \le e_{(N_{\text{elig}})}$$
   Count strictly smaller errors $N_{<} = \sum_{i=1}^{N_{\text{elig}}} \mathbb{I}(e_i < \tau)$ and determine the tie budget:
   $$T_{\text{tie}} = T - N_{<}$$
2. **Pass 2 (Mask assignment):** For each chunk, assign $m_i = 1$ to:
   - every weight with $e_i < \tau$, and
   - the first $T_{\text{tie}}$ weights (in deterministic tensor/chunk traversal order via `cumsum`) with $e_i = \tau$.

Equivalently, `lowest_error` solves:

$$\min_{\mathbf{m} \in \{0,1\}^{N_{\text{elig}}}} \sum_{i=1}^{N_{\text{elig}}} m_i e_i \qquad \text{subject to} \qquad \sum_{i=1}^{N_{\text{elig}}} m_i = T$$

#### Strategy B: `random` (Uniform Hypergeometric Chunk Sampling)
To draw a uniform random subset of exact size $T$ without materializing a global mask of length $N_{\text{elig}}$, `random_rounding_mask` streams over chunks $c = 1, 2, \dots$ of sizes $n_c$. Let $R_c$ be the number of remaining unvisited weights (starting at $R_1 = N_{\text{elig}}$) and $K_c$ be the remaining weights to select (starting at $K_1 = T$):

1. Draw the chunk quota $k_c$:
   $$k_c \sim \begin{cases} \operatorname{Hypergeometric}(\text{good}=K_c,\ \text{bad}=R_c - K_c,\ \text{sample}=n_c), & \text{if } n_c < R_c \\ K_c, & \text{if } n_c = R_c \end{cases}$$
2. Choose $k_c$ indices uniformly at random without replacement inside chunk $c$ using `torch.randperm(n_c)[:k_c]`.
3. Update $R_{c+1} = R_c - n_c$ and $K_{c+1} = K_c - k_c$.

By the chain rule for sampling without replacement, every subset of size $T$ out of $N_{\text{elig}}$ has equal probability $\binom{N_{\text{elig}}}{T}^{-1}$.

---

## 4. Eligibility Variants: Boundary & Projection Exclusion

In `src/fp4_runner.py`, `_decoder_entries` collects all `torch.nn.Linear` weight matrices under `model.model.layers` (let there be $L$ decoder layers indexed $l \in \{0, 1, \dots, L-1\}$). Non-linear modules (e.g., LayerNorm/RMSNorm) and layers outside `model.model.layers` (token embeddings and `lm_head`) are never included.

Let $\mathcal{W}_{\text{dec}}$ denote all decoder `nn.Linear` weights. Each variant defines its eligible set $\mathcal{W}_{\text{elig}} \subseteq \mathcal{W}_{\text{dec}}$ and configured selection method(s) as follows:

| Variant | Script | Eligible Weight Set $\mathcal{W}_{\text{elig}}$ | Configured Selections (`config/benchmark.yaml`) |
| :--- | :--- | :--- | :--- |
| **`random`** | [`scripts/fp4_random_rounding.py`](scripts/fp4_random_rounding.py) | $\mathcal{W}_{\text{dec}}$ (all decoder linear layers) | `["random"]` |
| **`selective`** | [`scripts/fp4_selective_rounding.py`](scripts/fp4_selective_rounding.py) | $\mathcal{W}_{\text{dec}}$ (all decoder linear layers) | `["lowest_error"]` |
| **`exclude_boundary`** | [`scripts/fp4_exclude_boundary.py`](scripts/fp4_exclude_boundary.py) | $\{W \in \mathcal{W}_{\text{dec}} \mid \text{layer}(W) \notin \{0, L-1\}\}$ | `["lowest_error", "random"]` |
| **`exclude_projections`** | [`scripts/fp4_exclude_projections.py`](scripts/fp4_exclude_projections.py) | $\mathcal{W}_{\text{dec}} \setminus \mathcal{W}_{\text{excl}}$ (see below) | `["lowest_error", "random"]` |

### How `exclude_boundary` Works
`_eligible_entries` filters out every weight whose parameter name starts with `"model.layers.0."` or `f"model.layers.{len(layers) - 1}."`. Thus, all attention and MLP linear projections in the **first** decoder layer ($l = 0$) and the **last** decoder layer ($l = L - 1$) remain completely in FP16, while intermediate layers $l \in \{1, \dots, L-2\}$ participate in FP4 selection and rounding.

### How `exclude_projections` Works
Instead of excluding entire boundary layers, `_eligible_entries` excludes four specific sensitive boundary projection matrices:
$$\mathcal{W}_{\text{excl}} = \left\{
\begin{array}{l}
\texttt{model.layers.0.self\_attn.q\_proj.weight}, \\
\texttt{model.layers.0.self\_attn.k\_proj.weight}, \\
\texttt{model.layers.0.self\_attn.v\_proj.weight}, \\
\texttt{model.layers.\{L-1\}.mlp.down\_proj.weight}
\end{array}
\right\}$$

The implementation explicitly checks that all four tensors exist in the model and that no eligible tensor aliases the same underlying storage (`id(weight)`) as any excluded tensor.

---

## 5. Sweep Schedule & Target Calculation

`_sweep_percentages()` generates the percentage sequence from `start_percent = 1`, `step_percent = 5`, `end_percent = 100`:
$$p \in \{1, 5, 10, 15, \dots, 95, 100\}$$

`_sweep_targets(denominator, eligible_count)` computes the target count $T$ using a variant-dependent denominator $D$:
- For **`random`**, **`selective`**, and **`exclude_boundary`**:
  $$D = \sum_{W \in \mathcal{W}_{\text{dec}}} |W| \qquad (\text{total decoder linear weights})$$
- For **`exclude_projections`**:
  $$D = \sum_{\theta \in \Theta_{\text{model}}} |\theta| \qquad (\text{all model parameters, including embeddings and norms})$$

At each percentage $p$:
$$T_{\text{raw}} = \left\lfloor D \cdot \frac{p}{100} \right\rfloor$$

- If $T_{\text{raw}} < N_{\text{elig}}$, the step runs with `fraction` $= p / 100$, `target` $= T_{\text{raw}}$, and `final = False`.
- Once $T_{\text{raw}} \ge N_{\text{elig}}$, the sweep yields a final point with `fraction` $= N_{\text{elig}} / D$, `target` $= N_{\text{elig}}$ (rounding 100% of eligible weights), `final = True`, and terminates early.

The reported `selected_fraction` is $T / D$.

---

## 6. Mixed-Precision Packing & Storage Model

When `simulate_fp4` writes `fp4_weights.bin` via `pack_fp4_chunk`, each chunk of $n$ weights stores:
1. **Selection bitmask:** $\lceil n / 8 \rceil$ bytes (`np.packbits(mask, bitorder="little")`, 1 bit per weight).
2. **Packed 4-bit codes for selected weights ($m_i = 1$):** $\lceil k / 2 \rceil$ bytes (2 nibbles per byte, where $k = \sum m_i$ in the chunk). Each 4-bit code packs `indices[mask] | (signbit << 3)`.
3. **Unselected FP16 weights ($m_i = 0$):** $2(n - k)$ bytes stored verbatim as `<f2`.
4. **Group scales:** $4 \cdot \lceil n / G \rceil$ bytes storing one `float32` (`<f4`) scale per group of 64 weights.

Accordingly, `simulate_fp4` computes the analytical packed parameter size in bytes from total FP16 parameter bytes $B_{\text{FP16}}$, eligible weight count $N_{\text{elig}}$, selected count $T$, and total group count $G_{\text{total}} = \sum_{W \in \mathcal{W}_{\text{elig}}} \lceil |W| / G \rceil$:

$$B_{\text{bits}} = 4 T + 16 (N_{\text{elig}} - T) + N_{\text{elig}} + 32 G_{\text{total}}$$

$$\text{Estimated Packed Bytes} = B_{\text{FP16}} - 2 N_{\text{elig}} + \frac{B_{\text{bits}}}{8}$$

During `load_packed_checkpoint`, `unpack_fp4_chunk` reconstructs each selected weight back into `float16` via:

$$\hat{w}_i = \operatorname{copysign}\!\left(\mathcal{L}[\text{code}_i \ \& \ 7] \cdot s_{\lfloor i_{\text{chunk}} / G \rfloor},\ \begin{cases} -1.0 & \text{if } (\text{code}_i \ \& \ 8) \ne 0 \\ +1.0 & \text{otherwise} \end{cases}\right)$$

and `verify_reloaded_checkpoint` asserts bit-for-bit equality (viewing `float16` as `int16`) against the in-memory model before running perplexity, generation, and BoolQ evaluations.
