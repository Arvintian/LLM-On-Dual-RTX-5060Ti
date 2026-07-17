## 1. Core Hardware Configuration: Precise Matching of VRAM and PCIe Bandwidth

| Component | Model | Notes |
|------|------|------------|------|
| **Motherboard** | MSI MPG Z690 CARBON WIFI | **Critical**: Supports two PCIe 5.0 x8 channels, perfectly matching two GPUs |
| **CPU** | Intel i5-12600KF | Cheap and sufficient |
| **Memory** | DDR5 32GB | Recommended upgrade to 64GB; testing shows 32GB is just enough to load a 35B model |
| **GPU** | NVIDIA RTX 5060 Ti 16GB ×2 | |

> **Why choose a motherboard with dual PCIe 5.0 x8?**
> PCIe 5.0 x8 provides 32 GB/s bidirectional bandwidth, preventing bandwidth bottlenecks during inference for models that fit within 32GB of VRAM.

---

## 2. Model Selection and Quantization Strategy

- **Model**: `nvidia/Qwen3.6-35B-A3B-NVFP4` or `nvidia/Qwen3.6-27B-NVFP4`
  - NVFP4 quantization significantly reduces VRAM usage with almost no performance loss, while leveraging BlackWell FP4 hardware acceleration.
- **Context Length**: 100k+
  - Sufficient to cover most daily use cases.

---

## 3. Docker Deployment Commands

### Qwen3.6-35B-A3B-NVFP4

```bash
docker run -d --name vllm --restart unless-stopped --runtime nvidia --gpus all \
-e HF_ENDPOINT=https://hf-mirror.com \
-v /opt/vllm-cache:/root/.cache \
-p 11808:11808 \
--ipc=host \
vllm/vllm-openai:v0.23.0 \
nvidia/Qwen3.6-35B-A3B-NVFP4 \
--served-model-name qwen3.6-local \
--pipeline-parallel-size 1 \
--tensor-parallel-size 2 \
--gpu-memory-utilization 0.89 \
--quantization modelopt \
--kv-cache-dtype fp8_e4m3 \
--reasoning-parser qwen3 \
--tool-call-parser qwen3_coder \
--enable-auto-tool-choice \
--enable-prefix-caching \
--enable-chunked-prefill \
--default-chat-template-kwargs '{"enable_thinking": false,"preserve_thinking": true}' \
--max-model-len 131072 \
--max-num-seqs 2 \
--max-num-batched-tokens 4096 \
--port 11808
```

### Qwen3.6-27B-NVFP4

```bash
docker run -d --name vllm --restart unless-stopped --runtime nvidia --gpus all \
-e HF_ENDPOINT=https://hf-mirror.com \
-v /opt/vllm-cache:/root/.cache \
-p 11808:11808 \
--ipc=host \
vllm/vllm-openai:v0.25.1 \
nvidia/Qwen3.6-27B-NVFP4 \
--served-model-name qwen3.6-local \
--pipeline-parallel-size 1 \
--tensor-parallel-size 2 \
--gpu-memory-utilization 0.92 \
--quantization modelopt \
--kv-cache-dtype fp8_e4m3 \
--speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
--reasoning-parser qwen3 \
--tool-call-parser qwen3_xml \
--enable-auto-tool-choice \
--enable-prefix-caching \
--enable-chunked-prefill \
--default-chat-template-kwargs '{"enable_thinking": false,"preserve_thinking": true}' \
--max-model-len 102400 \
--max-num-seqs 2 \
--max-num-batched-tokens 4096 \
--port 11808
```


---

## 4. Performance Results

### Qwen3.6-35B-A3B-NVFP4

After the model and KV Cache are loaded, stable operation consumes approximately **28GB** of VRAM.

|            test |               t/s |      peak t/s |       ttfr (ms) |    est_ppt (ms) |   e2e_ttft (ms) |
|:--------------|------------------:|--------------:|----------------:|----------------:|----------------:|
|          pp2048 | 15973.41 ± 198.00 |               |   238.84 ± 4.21 |   114.97 ± 4.21 |   238.84 ± 4.21 |
|            tg32 |     107.80 ± 1.57 | 111.30 ± 1.62 |                 |                 |                 |
|  pp2048 @ d4096 |   9762.62 ± 26.69 |               |   678.54 ± 4.39 |   554.67 ± 4.39 |   678.54 ± 4.39 |
|    tg32 @ d4096 |     106.13 ± 1.13 | 109.57 ± 1.17 |                 |                 |                 |
|  pp2048 @ d8192 |    8723.16 ± 6.59 |               |  1170.62 ± 3.55 |  1046.75 ± 3.55 |  1170.62 ± 3.55 |
|    tg32 @ d8192 |     106.52 ± 3.33 | 109.98 ± 3.44 |                 |                 |                 |
| pp2048 @ d16384 |    7915.58 ± 6.69 |               |  2224.96 ± 8.50 |  2101.09 ± 8.50 |  2226.21 ± 9.47 |
|   tg32 @ d16384 |     112.28 ± 0.29 | 115.92 ± 0.30 |                 |                 |                 |
| pp2048 @ d32768 |    6860.43 ± 8.89 |               | 4736.31 ± 15.21 | 4612.44 ± 15.21 | 4737.87 ± 15.08 |
|   tg32 @ d32768 |     111.89 ± 1.43 | 115.51 ± 1.47 |                 |                 |                 |

**Generation speed is stable at 100~112 tok/s**.

### Qwen3.6-27B-NVFP4

After the model and KV Cache are loaded, stable operation consumes approximately **30GB** of VRAM.

|            test |             t/s |     peak t/s |         ttfr (ms) |      est_ppt (ms) |     e2e_ttft (ms) |
|:--------------|----------------:|-------------:|------------------:|------------------:|------------------:|
|          pp2048 | 1304.43 ± 34.87 |              |   1606.39 ± 39.54 |   1435.28 ± 39.54 |   1606.39 ± 39.54 |
|            tg32 |    39.09 ± 2.72 | 40.36 ± 2.81 |                   |                   |                   |
|  pp2048 @ d4096 | 1478.87 ± 10.76 |              |   3937.43 ± 32.01 |   3766.33 ± 32.01 |   3937.43 ± 32.01 |
|    tg32 @ d4096 |    35.13 ± 3.57 | 36.18 ± 3.80 |                   |                   |                   |
|  pp2048 @ d8192 |  1496.41 ± 5.56 |              |   6357.96 ± 74.31 |   6186.85 ± 74.31 |   6357.96 ± 74.31 |
|    tg32 @ d8192 |    33.52 ± 2.39 | 34.57 ± 2.52 |                   |                   |                   |
| pp2048 @ d16384 | 1458.31 ± 27.17 |              | 11580.80 ± 328.04 | 11409.70 ± 328.04 | 11581.82 ± 328.01 |
|   tg32 @ d16384 |    34.92 ± 4.57 | 35.82 ± 5.03 |                   |                   |                   |
| pp2048 @ d32768 |  1401.01 ± 0.43 |              | 22677.08 ± 109.86 | 22505.97 ± 109.86 | 22678.61 ± 109.90 |
|   tg32 @ d32768 |    35.60 ± 2.70 | 36.76 ± 2.79 |                   |                   |                   |

**Generation speed is stable at approximately 40 tok/s**, with a significant increase in Time To First Token (TTFT) for long contexts.

---

## 5. Summary

- **High Cost-Performance**: Consumer-grade low-cost platform with moderate VRAM and compute power.
- **Quiet and Low Power Consumption**: Can be driven by a 750W power supply, suitable for home or small office environments.