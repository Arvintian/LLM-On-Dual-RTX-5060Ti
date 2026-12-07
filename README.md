## Core Hardware Configuration: Precise Matching of VRAM and PCIe Bandwidth

| Component | Model | Notes |
|:------|------:|------------:|
| **Motherboard** | MSI MPG Z690 CARBON WIFI | **Critical**: Supports two PCIe 5.0 x8 channels, perfectly matching two GPUs |
| **CPU** | Intel i5-12600KF | Cheap and sufficient |
| **Memory** | DDR5 64GB | Recommended upgrade to 64GB; testing shows 32GB is just enough to load a 35B model |
| **GPU** | NVIDIA RTX 5060 Ti 16GB ×2 | |

> **Why choose a motherboard with dual PCIe 5.0 x8?**
> PCIe 5.0 x8 provides 32 GB/s bidirectional bandwidth, preventing bandwidth bottlenecks during inference for models that fit within 32GB of VRAM.

## Benchmark tool

[llm-benchy](https://github.com/Arvintian/llm-benchy)

```
llm-benchy --tg 256 --runs 2 \
--base-url http://127.0.0.1:11808/v1 \
--depth 0 4096 16384 32768 --latency-mode generation
```

## Models Tested

| Model | Deployment | Notes |
|:------|:------|:------|
| [Qwen3.6-35B-A3B-NVFP4 / Qwen3.6-27B-NVFP4](Qwen3.6.md) | vLLM | NVFP4 quantization, 100k+ context, ~100-112 tok/s (35B-A3B) / ~40 tok/s (27B) |
| [Qwen3.8-27B-UD-Q4_K_M](Qwen3.8.md) | llama.cpp | GGUF Q4_K_M quantization, 160k context, ~70 tok/s |
| [Qwen4-35B-A3B-UD-Q4_K_M](Qwen4.md) | llama.cpp | GGUF Q4_K_M quantization, MTP spec decoding, 160k context, ~70-113 tok/s, ~29GB VRAM |

## Summary

- **High Cost-Performance**: Consumer-grade low-cost platform with moderate VRAM and compute power.
- **Quiet and Low Power Consumption**: Can be driven by a 750W power supply, suitable for home or small office environments.