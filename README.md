# Energon Side-Channel Research

Code for reproducing and extending **"Energon: Unveiling Transformers from
GPU Power and Thermal Side-Channels"** (Chaudhuri, Shukla, Bhattacharya,
Mukhopadhyay - IEEE/ACM ICCAD 2025).

The original paper (`Energon_Unveiling_Transformers_from_GPU_Power_and_Thermal_Side-Channels.pdf`)
shows that GPU power/thermal telemetry, sampled via `nvidia-smi`/`pynvml` at
user privilege, leaks architectural details of transformer models (encoder/
decoder layer counts, attention head counts, model family) - and that this
leaked info can bootstrap a black-box model-extraction attack.

## Contents

| File | Description |
|---|---|
| `validate_figure1.py` | Reproduces **Figure 1** of the paper on an **NVIDIA** GPU via `pynvml`: builds a custom transformer (1 encoder layer, 1 decoder layer, 8 heads, d_model=512) and a CNN, runs repeated inference while sampling GPU power, and plots the trace with encoder/decoder phases shaded (green/red) like the paper. |
| `validate_figure1_intel.py` | Same experiment adapted for **Intel Arc** GPUs: uses PyTorch's `xpu` backend for compute and `intel_power_monitor.py` for telemetry. |
| `intel_power_monitor.py` | Power monitor for Intel GPUs using the Level Zero **Sysman** API (`ze_loader.dll`) - the Intel-driver equivalent of NVIDIA's NVML. Derives instantaneous power from the GPU's energy counter (`P = dE/dt`). |
| `model_extraction_demo.py` | Stage-2 demo: black-box query + distillation attack. Trains a "victim" transformer classifier, then trains a smaller/differently-shaped "substitute" model purely on the victim's soft-label responses to random queries (no ground-truth labels) - showing the architecture leaked in Stage 1 can seed a functional model-extraction attack. |
| `test_intel_power.py` | Standalone probe confirming the Level Zero Sysman power/energy-counter API works on the target GPU. |
| `probe_npu_power.py` | Probe checking whether Level Zero exposes power telemetry for the system NPU (it does not - NPU uses a separate driver stack). |
| `figure1_validation_intel.png` | Example output plot from `validate_figure1_intel.py`. |
| `requirements.txt` | Python dependencies. |

## Setup

### NVIDIA GPU
```bash
pip install torch pynvml matplotlib numpy
python validate_figure1.py --duration 60
```

### Intel Arc GPU
```bash
pip install torch --index-url https://download.pytorch.org/whl/xpu
pip install matplotlib numpy
python validate_figure1_intel.py --duration 60
```

### Model extraction demo (either backend)
```bash
python model_extraction_demo.py
```

## Findings so far

- The qualitative pattern from Figure 1 - a flatter CNN power trace vs. a
  step-wise/"staircase" rising trace during autoregressive transformer
  decoding - partially reproduces on an Intel Arc iGPU, but the short
  encoder phase (<1ms for this model size) is invisible at typical
  power-telemetry sampling rates (~20 Hz), unlike the discrete GTX 1660 Ti
  used in the original paper.
- `model_extraction_demo.py` shows that, given the leaked architecture,
  black-box query distillation can reach near-perfect fidelity to a victim
  model with a smaller/different substitute architecture.

## Disclaimer

This is exploratory security research for educational purposes, building on
the responsibly-disclosed findings of the original Energon paper.
