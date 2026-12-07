## Model Selection and Quantization Strategy

- **Model**: `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (GGUF Q4_K_M)
- **Runtime**: llama.cpp v1.1.1
- **Context Length**: 160k

## Deployment Commands

```bash
llama-server \
--device CUDA0,CUDA1 \
--model unsloth/qwen4/35B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
--mmproj unsloth/qwen4/35B/mmproj-BF16.gguf \
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
--alias "qwen-local" \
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

## Performance Results

After the model and KV Cache are loaded, stable operation consumes approximately **29GB** of VRAM.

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