# Knowledge Transfer: Quantization-Aware Training (QAT) on Torchtune

## Technical Documentation

**Repository:** [`dheyoai/torchtune`](https://github.com/dheyoai/torchtune)  
**Branch:** [`dheyo_vn`](https://github.com/dheyoai/torchtune/tree/dheyo_vn)  
**Domain:** Per-layer, variable-bit-width QAT (GGUF-style schemes + MXFP4/MXFP6) on LLM fine-tunes

---

## 1. Overview

Post-training quantization (PTQ) is fast but often hurts reasoning quality. **Quantization-Aware Training** inserts **fake quantization** into the forward pass during fine-tuning so weights adapt to quantization noise while staying in bf16/fp32 for the optimizer. After training, `convert()` materializes real low-bit buffers.

Upstream torchtune/torchao QAT typically assumes a **single** scheme (e.g. int8 dynamic act + int4 weights) for every linear. Production GGUF and research MX formats need **different bit-widths per layer**. This branch adds:

- `Int8DynActIntVarWeightQATQuantizer` (`8davarw-qat`)
- Per-layer scheme maps (`quant_config_example.json`)
- MXFP4 / MXFP6 fake-quant dtypes
- Optional **delayed** fake quant (`fake_quant_after_n_steps`)

| Piece | Choice |
|-------|--------|
| Activations | int8 dynamic per-token |
| Weights | Per-layer `Q*_K` / `Q*_0` / `MXFP*` from JSON |
| Recipes | `qat_distributed` / `qat_single_device` |
| Example models | Qwen2.5-1.5B-Instruct; DeepSeek-R1-Distill-Qwen-1.5B |

---

## 2. Motivation

```text
Uniform int4 everywhere
        │
        ▼
Sensitive layers (attention out, early FFN, …) over-compressed
Insensitive layers under-compressed
        │
        ▼
Task metrics drop even when average weight SNR looks fine
```

Layer-wise GGUF recipes already exist for llama.cpp — but training usually does not **see** those schemes. This work teaches the network, during SFT/QAT, the exact fake-quant numerics of the **deployment map**.

MXFP formats (OCP microscaling) add block scales (E8M0) that standard int QAT configs do not cover; float-aware fake quant wrappers close that gap.

---

## 3. Objectives

- Support per-layer GGUF-like and MX schemes during QAT prepare/convert.  
- Keep activations on a shared int8 dynamic path.  
- Allow delayed fake quant so early steps stabilize in full precision.  
- Measure MX fake-quant error (MSE / SNR) — see `docs/mxfp_results.md`.  
- Provide runnable YAMLs for Qwen2.5 and distilled DeepSeek-R1 1.5B.  
- Register cleanly in `torchtune.training.quantization` as mode `8davarw-qat`.

---

## 4. System Architecture

```mermaid
flowchart TD
    A[HF / torchtune checkpoint] --> B[prepare]
    J[per_layer_quant_config.json] --> B
    B --> C[Linear → Int8DynActIntVarWeightQATLinear<br/>per-layer FakeQuantizeConfig]
    C --> D{fake_quant_after_n_steps?}
    D -->|yes| E[Disable FQ until step N]
    D -->|no| F[Train with FQ on]
    E --> F
    F --> G[Enable FQ if delayed]
    G --> H[convert]
    H --> I[Int8DynActIntVarWeightLinear<br/>packed scales / zeros / bits]
    I --> K[eleuther_eval / generate]
```

### 4.1 High-level lifecycle

```text
Checkpoint
    → prepare(model, quant_config_json)     # insert fake quant
    → (optional) delay FQ for N steps
    → fine-tune (loss as usual)
    → convert(model)                       # real quantized linears
    → eval / generate with matching quantizer mode
```

### 4.2 Module stack

```mermaid
flowchart LR
    Q[quantization.py<br/>registers 8davarw-qat] --> D[dheyo_qat.py<br/>Quantizer + bit_map]
    D --> A[dheyo_qat_api.py<br/>FakeQuantizeConfigWrapper]
    D --> L[dheyo_qat_linear.py]
    L --> F[dheyo_fake_quantizer.py]
    F --> P[dheyo_quant_primitives.py<br/>TorchAODTypeFloat]
```

---

## 5. Method

### 5.1 Fake quantization (concept)

```text
PTQ:   x_q = cast(round(clamp(x/s + zp)))     # true low-bit
QAT:   x_fq = (round(clamp(x/s + zp)) - zp)*s # still float; grads flow
```

### 5.2 Per-layer `bit_map`

JSON values such as `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, `MXFP6_E2M3`, `MXFP6_E3M2` map to `{bits, group_size}`.

GGUF-style keys (`blk.N.attn_q.weight`) are resolved from torchtune names (`layers.N.attn.q_proj`) via `convert_layer_name()`.

### 5.3 MXFP path

MXFP4 (E2M1) and MXFP6 (E2M3 / E3M2) use `FakeQuantizeConfigWrapper` + `TorchAODTypeFloat` with symmetric float group qparams (block size 32, E8M0-style scales). Error table on a ~2.35M matrix: `docs/mxfp_results.md` (MXFP6_E2M3 strongest SNR among MX formats tested).

### 5.4 Delayed fake quantization

`fake_quant_after_n_steps` (e.g. 1000) uses `disable_8davarw_fake_quant` at step 0 and `enable_8davarw_fake_quant` at step N so early optimization is not dominated by quant noise.

---

## 6. Code Map

| Path | Role |
|------|------|
| [`torchtune/training/dheyo_qat.py`](./torchtune/training/dheyo_qat.py) | Quantizer, prepare/convert, `bit_map` |
| [`torchtune/training/dheyo_qat_api.py`](./torchtune/training/dheyo_qat_api.py) | Float-aware fake-quant config |
| [`torchtune/training/dheyo_fake_quantizer.py`](./torchtune/training/dheyo_fake_quantizer.py) | Per-group FQ forward |
| [`torchtune/utils/dheyo_quant_primitives.py`](./torchtune/utils/dheyo_quant_primitives.py) | Sub-byte float dtypes / bounds |
| [`torchtune/training/quantization.py`](./torchtune/training/quantization.py) | Mode registration + enable/disable hooks |
| [`recipes/qat_distributed.py`](./recipes/qat_distributed.py) | Distributed recipe + delay FQ |
| [`recipes/configs/qwen2_5/1.5B_qat_full.yaml`](./recipes/configs/qwen2_5/1.5B_qat_full.yaml) | Qwen2.5 Instruct + OpenThoughts |
| [`recipes/configs/distilled_qwen2_5/1.5B_qat_full.yaml`](./recipes/configs/distilled_qwen2_5/1.5B_qat_full.yaml) | Distill-Qwen + GSM8k + delay |
| [`quant_config_example.json`](./quant_config_example.json) | Example per-layer map |
| [`docs/mxfp_results.md`](./docs/mxfp_results.md) | MX encoding + error metrics |

Datasets: `torchtune/datasets/_open_thoughts.py`, `_gsm8k.py`.

---

## 7. Running

```bash
git clone git@github.com:dheyoai/torchtune.git
cd torchtune && git checkout dheyo_vn && pip install -e .
tune download <model> --output-dir <dir>

tune run --nproc_per_node 2 qat_distributed \
  --config recipes/configs/<yaml>
```

Update YAML: `output_dir`, checkpoint/tokenizer paths, `per_layer_quant_config_json`, optional `fake_quant_after_n_steps`.

Upstream fixed scheme remains `8da4w-qat`. Variable-weight Dheyo path: **`8davarw-qat`**.

---

## 8. References

| Resource | Description |
|----------|-------------|
| [`README.md`](./README.md) | Dheyo setup |
| [`recipes/quantization.md`](./recipes/quantization.md) | Quantize / eval / generate |
| [QAT tutorial](./docs/source/tutorials/qat_finetune.rst) | prepare → train → convert |
| [OCP MX formats](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | Microscaling spec |
| [arXiv:2310.10537](https://arxiv.org/pdf/2310.10537) | Related low-precision background |

---

## 9. Conclusion

Variable-bit QAT aligns **training numerics** with **deployment layer maps**. Fake quant teaches the model the noise of Q4_K / MXFP6 / … per layer; convert emits the buffers those maps expect. Use delayed FQ when early instability appears, and treat MX docs as the source of truth for float microscaling error characteristics.
