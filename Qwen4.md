## Model Selection and Quantization Strategy

- **Model**: `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (GGUF Q4_K_M)
- **Runtime**: llama.cpp v1.1.1
- **Context Length**: 160k

## Deployment Commands

### With MTP Speculative Decoding + q8_0 KV Cache (Recommended)

```bash
llama-server \
--device CUDA0,CUDA1 \
--model unsloth/qwen4/35B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
--mmproj unsloth/qwen4/35B/mmproj-BF16.gguf \
--spec-type draft-mtp --spec-draft-n-max 2 \
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
--alias "qwen-local" \
--cache-type-k q8_0 --cache-type-v q8_0 \
--fit off --flash-attn on \
--reasoning-preserve --reasoning auto \
--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 \
--image-min-tokens 1024 \
--batch-size 2048 --ubatch-size 1024 -ngl 99 \
--split-mode layer \
--ctx-checkpoints 32 \
--cache-ram 32768 --cache-idle-slots \
--parallel 2 --kv-unified \
--cache-prompt --cache-reuse 256 \
--metrics \
--ctx-size 163840 \
--host 0.0.0.0 --port 11707
```

> Notes:
> - `--api-key` and local absolute paths (`slot-save-path` etc.) omitted; adjust to your own environment.
> - `per_layer_token_embd` offloaded to CPU and `--cache-ram 32768` enable prompt cache offloading to RAM.
> - Without MTP speculative decoding, simply remove `--spec-type draft-mtp --spec-draft-n-max 2` (and optionally the q8_0 KV cache flags).

## Performance Results

After the model and KV Cache are loaded, stable operation consumes approximately **29GB** of VRAM.

### With MTP Speculative Decoding + q8_0 KV Cache

Prefill ≈ 2.4k~2.9k t/s

| model      |             test |              t/s |      peak t/s |         ttfr (ms) |      est_ppt (ms) |     e2e_ttft (ms) |
|:---------- |----------------: |----------------: |-------------: |-----------------: |-----------------: |-----------------: |
| qwen-local |           pp2048 |  2377.95 ± 11.58 |               |     840.34 ± 1.08 |     712.17 ± 1.15 |     840.44 ± 1.15 |
| qwen-local |            tg256 |     97.52 ± 7.64 | 106.50 ± 6.50 |                   |                   |                   |
| qwen-local |  pp2048 @ d16384 |  2878.70 ± 40.55 |               |   5437.98 ± 89.55 |   5309.73 ± 89.55 |   5438.00 ± 89.55 |
| qwen-local |   tg256 @ d16384 |    102.54 ± 2.43 | 113.00 ± 2.00 |                   |                   |                   |
| qwen-local |  pp2048 @ d32768 | 2814.62 ± 137.90 |               | 10441.21 ± 581.33 | 10313.00 ± 581.30 | 10441.27 ± 581.30 |
| qwen-local |   tg256 @ d32768 |     92.87 ± 4.34 | 104.00 ± 6.00 |                   |                   |                   |
| qwen-local | pp2048 @ d131072 |  2653.53 ± 21.67 |               | 41759.53 ± 231.86 | 41631.33 ± 231.89 | 41759.59 ± 231.89 |
| qwen-local |  tg256 @ d131072 |     68.82 ± 4.38 |  79.00 ± 1.00 |                   |                   |                   |

**Generation speed reaches ~69-113 tok/s (typically ~93-103 tok/s)** with MTP enabled; prefill is slightly lower but TTFT at 131k grows to ≈42s.

### Without MTP (Baseline)

Prefill ≈ 2.7k~4.0k t/s

| model      |             test |              t/s |     peak t/s |         ttfr (ms) |      est_ppt (ms) |     e2e_ttft (ms) |
|:---------- |----------------: |----------------: |------------: |-----------------: |-----------------: |-----------------: |
| qwen-local |           pp2048 |  2731.58 ± 87.45 |              |    726.85 ± 23.14 |    624.74 ± 23.11 |    726.89 ± 23.11 |
| qwen-local |            tg256 |     92.04 ± 1.09 | 96.50 ± 2.50 |                   |                   |                   |
| qwen-local |  pp2048 @ d16384 | 3953.02 ± 163.55 |              |  4043.44 ± 162.44 |  3941.31 ± 162.44 |  4043.46 ± 162.44 |
| qwen-local |   tg256 @ d16384 |     84.96 ± 0.01 | 89.00 ± 1.00 |                   |                   |                   |
| qwen-local |  pp2048 @ d32768 | 3634.29 ± 259.48 |              |  8150.11 ± 580.65 |  8047.97 ± 580.65 |  8150.13 ± 580.65 |
| qwen-local |   tg256 @ d32768 |     86.01 ± 1.66 | 91.50 ± 0.50 |                   |                   |                   |
| qwen-local | pp2048 @ d131072 |  3463.02 ± 18.71 |              | 31993.28 ± 174.17 | 31891.14 ± 174.17 | 31993.30 ± 174.17 |
| qwen-local |  tg256 @ d131072 |     75.82 ± 0.62 | 79.50 ± 0.50 |                   |                   |                   |

**Generation speed is stable at approximately 76~96 tok/s**, with a notable increase in TTFT for long contexts (≈32s at 131k).