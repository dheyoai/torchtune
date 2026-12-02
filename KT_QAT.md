# Knowledge Transfer: Quantization-Aware Training (QAT) on Torchtune

## Overview

This work extends [torchtune](https://github.com/pytorch/torchtune) / [torchao](https://github.com/pytorch/ao) Quantization-Aware Training to support **per-layer dynamic weight quantization schemes** (GGUF-style `Q*_K` / `Q*_0` families and **MXFP4 / MXFP6** microscaling formats), rather than a single fixed int4 weight config for the whole model.

Training still uses **fake quantization**: weights and activations are quantized-and-dequantized in the original dtype (e.g. bf16) so the optimizer adapts to quantization noise. After training, `convert()` materializes the quantized linear layers.

**Branch:** [`dheyo_vn`](https://github.com/dheyoai/torchtune/tree/dheyo_vn) on `dheyoai/torchtune`  
**Core quantizer:** `Int8DynActIntVarWeightQATQuantizer` (`8davarw-qat`)  
**Activation scheme:** int8 dynamic per-token  
**Weight scheme:** per-layer variable bit-width / format from a JSON config

---

## References

| Resource | Description |
|---|---|
| [`docs/mxfp_results.md`](./docs/mxfp_results.md) | MXFP4 / MXFP6 encoding details and fake-quant error metrics (MSE / SNR) |
| [`README.md`](./README.md) | Dheyo setup and how to launch QAT |
| [`recipes/quantization.md`](./recipes/quantization.md) | Upstream torchtune QAT + post-train quantize / eval / generate flow |
| [torchtune QAT tutorial](./docs/source/tutorials/qat_finetune.rst) | Conceptual prepare → train → convert pipeline |
| [OCP Microscaling (MX) Formats](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | MX block-scale format specification |
| [arXiv:2310.10537](https://arxiv.org/pdf/2310.10537) | Related low-precision / MX background |

---

## Code

### Repository

| Item | Location |
|---|---|
| Clone | `git@github.com:dheyoai/torchtune.git` |
| Branch | `dheyo_vn` |
| Setup | `pip install -e .` (see `README.md`; AMD notes for ROCm nightlies) |

### Dheyo QAT stack

| Path | Description |
|---|---|
| [`torchtune/training/dheyo_qat.py`](./torchtune/training/dheyo_qat.py) | `Int8DynActIntVarWeightQATQuantizer`, `prepare()` / `convert()`, `bit_map`, per-layer linear swap |
| [`torchtune/training/dheyo_qat_api.py`](./torchtune/training/dheyo_qat_api.py) | `FakeQuantizeConfigWrapper` — extends torchao configs for sub-byte float dtypes |
| [`torchtune/training/dheyo_qat_linear.py`](./torchtune/training/dheyo_qat_linear.py) | `FakeQuantizedLinearWrapper` used during QAT |
| [`torchtune/training/dheyo_fake_quantizer.py`](./torchtune/training/dheyo_fake_quantizer.py) | `FakeQuantizerWrapper` — float-aware per-group fake quant |
| [`torchtune/training/dheyo_utils.py`](./torchtune/training/dheyo_utils.py) | Symmetric float qparams helpers |
| [`torchtune/utils/dheyo_quant_primitives.py`](./torchtune/utils/dheyo_quant_primitives.py) | `TorchAODTypeFloat` (e.g. `FLOAT4_E2M1`, `FLOAT6_E2M3`, `FLOAT6_E3M2`) and bounds |
| [`torchtune/training/quantization.py`](./torchtune/training/quantization.py) | Registers `Int8DynActIntVarWeightQATQuantizer` as mode `8davarw-qat`; enable/disable fake-quant hooks |

### Recipes and configs

| Path | Description |
|---|---|
| [`recipes/qat_distributed.py`](./recipes/qat_distributed.py) | Distributed QAT recipe — loads `per_layer_quant_config_json`, calls `quantizer.prepare()`, supports delayed fake quant |
| [`recipes/qat_single_device.py`](./recipes/qat_single_device.py) | Single-device QAT recipe |
| [`recipes/configs/qwen2_5/1.5B_qat_full.yaml`](./recipes/configs/qwen2_5/1.5B_qat_full.yaml) | Qwen2.5-1.5B Instruct QAT (OpenThoughts-114k) |
| [`recipes/configs/distilled_qwen2_5/1.5B_qat_full.yaml`](./recipes/configs/distilled_qwen2_5/1.5B_qat_full.yaml) | DeepSeek-R1-Distill-Qwen-1.5B QAT (GSM8k); includes `fake_quant_after_n_steps` |
| [`quant_config_example.json`](./quant_config_example.json) | Example per-layer GGUF-style scheme map (`blk.*.attn_*` / `ffn_*` → `Q*_K` / `MXFP*`) |
| [`sample_dynamic_fake_quant.md`](./sample_dynamic_fake_quant.md) | Example layer → scheme mapping dump from a run |

### Datasets added for QAT runs

| Path | Description |
|---|---|
| [`torchtune/datasets/_open_thoughts.py`](./torchtune/datasets/_open_thoughts.py) | OpenThoughts-114k (with deepseek reasoning in assistant responses) |
| [`torchtune/datasets/_gsm8k.py`](./torchtune/datasets/_gsm8k.py) | GSM8k builder used by the distilled Qwen QAT config |

---

## Method

```
HF / torchtune checkpoint
    →  quantizer.prepare(model, per_layer_quant_config_json)
         replaces Linear → Int8DynActIntVarWeightQATLinear
         with per-layer weight fake-quant config from bit_map[scheme]
    →  (optional) disable fake quant until step N  [fake_quant_after_n_steps]
    →  distributed / single-device fine-tune
    →  re-enable fake quant (if delayed)
    →  quantizer.convert(model)
         QAT linear → Int8DynActIntVarWeightLinear (real quantized buffers)
    →  eval / generate via eleuther_eval / generate recipes
```

### Per-layer schemes (`bit_map`)

Schemes are selected from JSON values such as `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, plus MX formats `MXFP4`, `MXFP6_E2M3`, `MXFP6_E3M2`. Each entry maps to `{bits, group_size}` (e.g. `Q4_K` → 4-bit / group 256; `MXFP4` → 4-bit / group 32 with E8M0 block scales).

Layer names in the JSON use GGUF-style keys (`blk.N.attn_q.weight`, …). Torchtune module names (`layers.N.attn.q_proj`, …) are converted via `convert_layer_name()` before lookup.

### MXFP fake quantization

MXFP4 (E2M1) and MXFP6 (E2M3 / E3M2) use `FakeQuantizeConfigWrapper` with `TorchAODTypeFloat` dtypes and symmetric float group qparams. Error characteristics on a ~2.35M weight matrix are reported in `docs/mxfp_results.md` (MXFP6_E2M3 strongest SNR among the MX formats tested).

### Delayed fake quantization

Config key `fake_quant_after_n_steps` (e.g. `1000` on the distilled Qwen config) disables fake quant at step 0 and re-enables it at step N via `enable_8davarw_fake_quant` / `disable_8davarw_fake_quant`. This lets early training steps adapt in full precision before quantization noise is introduced.

---

## Running

### Setup

```bash
git clone git@github.com:dheyoai/torchtune.git
cd torchtune
git checkout dheyo_vn
pip install -e .
```

### Download model

```bash
tune download <model> --output-dir <your_output_dir>
```

Examples used in configs: `Qwen/Qwen2.5-1.5B-Instruct`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`.

### Distributed QAT

```bash
tune run --nproc_per_node 2 qat_distributed \
  --config recipes/configs/<path_to_yaml_config_file>
```

Update in the YAML:

- `output_dir`, tokenizer paths, and `checkpointer.checkpoint_dir`
- `per_layer_quant_config_json` → local path to a scheme map (see `quant_config_example.json`)
- optional `fake_quant_after_n_steps`

Checkpoints and trainer state are written under `output_dir`.

### Supported quant modes

All registered modes live in [`torchtune/training/quantization.py`](./torchtune/training/quantization.py). The Dheyo variable-weight path is **`8davarw-qat`** (`Int8DynActIntVarWeightQATQuantizer`). Upstream fixed int4 QAT remains available as `8da4w-qat`.
