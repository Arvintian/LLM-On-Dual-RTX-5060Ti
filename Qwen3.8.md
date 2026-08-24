## Model Selection and Quantization Strategy

- **Model**: `unsloth/Qwen3.8-27B-UD-Q4_K_M`
- **Context Length**: 160k


## Deployment Commands

```
llama-server \
--model unsloth/qwen3.8/Qwen3.8-27B-UD-Q4_K_M.gguf \
--mmproj unsloth/qwen3.8/mmproj-BF16.gguf \
--alias "qwen-local" \
--cache-type-k q8_0 --cache-type-v q8_0 --fit off --flash-attn on \
--chat-template-kwargs '{"enable_thinking": false,"preserve_thinking": true}' \
--spec-default --spec-type draft-mtp --spec-draft-n-max 2 \
--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 \
--ctx-checkpoints 32 --batch-size 2048 --ubatch-size 1024 -ngl 99 \
--split-mode tensor \
--ctx-size 163840 \
--host 0.0.0.0 --port 11808
```

## Performance Results

After the model and KV Cache are loaded, stable operation consumes approximately **28GB** of VRAM.

```
llm-benchy --tg 256 --runs 2 \
--base-url http://127.0.0.1:11808/v1 \
--depth 0 4096 16384 32768 --latency-mode generation --enable-prefix-caching
```

Prefill ≈ 1.3k t/s

```
84.45.435.759 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =   6144, progress = 0.22, t =   3.94 s / 1558.07 tokens per second
84.46.797.373 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =   8192, progress = 0.30, t =   5.30 s / 1544.36 tokens per second
84.48.180.932 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  10240, progress = 0.37, t =   6.68 s / 1531.81 tokens per second
84.49.581.146 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  12288, progress = 0.45, t =   8.08 s / 1520.04 tokens per second
84.51.002.169 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  14336, progress = 0.52, t =   9.50 s / 1508.51 tokens per second
84.52.442.995 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  16384, progress = 0.60, t =  10.94 s / 1497.54 tokens per second
84.53.900.793 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  18432, progress = 0.67, t =  12.40 s / 1486.85 tokens per second
84.55.381.125 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  20480, progress = 0.75, t =  13.88 s / 1475.93 tokens per second
84.56.882.117 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  22528, progress = 0.82, t =  15.37 s / 1465.32 tokens per second
84.58.419.749 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  24576, progress = 0.90, t =  16.91 s / 1453.66 tokens per second
84.59.793.052 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  26314, progress = 0.96, t =  18.29 s / 1438.70 tokens per second
85.04.139.353 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  27330, progress = 1.00, t =  19.34 s / 1413.13 tokens per second
85.04.375.003 I slot print_timing: id  0 | task 4914 | prompt processing, n_tokens =  27338, progress = 1.00, t =  19.62 s / 1393.52 tokens per second
```

Generate ≈ 70 t/s

| model      |            test |             t/s |      peak t/s |        ttfr (ms) |     est_ppt (ms) |    e2e_ttft (ms) |
|:---------- |---------------: |---------------: |-------------: |----------------: |----------------: |----------------: |
| qwen-local |          pp2048 | 1508.55 ± 17.27 |               |  1365.24 ± 51.28 |  1120.87 ± 51.28 |  1365.29 ± 51.31 |
| qwen-local |           tg256 |    69.78 ± 8.55 | 79.00 ± 10.00 |                  |                  |                  |
| qwen-local |  ctx_pp @ d4096 | 1422.40 ± 10.01 |               |  2609.58 ± 23.08 |  2365.21 ± 23.08 |  2609.60 ± 23.08 |
| qwen-local |  ctx_tg @ d4096 |    64.77 ± 7.86 | 77.00 ± 14.00 |                  |                  |                  |
| qwen-local |  pp2048 @ d4096 | 1590.68 ± 30.90 |               |  1532.36 ± 25.02 |  1287.98 ± 25.02 |  1532.37 ± 25.02 |
| qwen-local |   tg256 @ d4096 |    60.06 ± 6.04 |  71.50 ± 6.50 |                  |                  |                  |
| qwen-local | ctx_pp @ d16384 |  1449.87 ± 1.07 |               |  9631.75 ± 69.94 |  9387.37 ± 69.94 |  9631.76 ± 69.94 |
| qwen-local | ctx_tg @ d16384 |    65.82 ± 1.41 |  76.00 ± 3.00 |                  |                  |                  |
| qwen-local | pp2048 @ d16384 |  1445.73 ± 9.96 |               |   1661.03 ± 9.76 |   1416.65 ± 9.76 |   1661.08 ± 9.80 |
| qwen-local |  tg256 @ d16384 |    54.83 ± 3.29 |  67.00 ± 8.00 |                  |                  |                  |
| qwen-local | ctx_pp @ d32768 |  1394.87 ± 1.30 |               | 19801.07 ± 63.39 | 19556.70 ± 63.39 | 19801.09 ± 63.38 |
| qwen-local | ctx_tg @ d32768 |    54.99 ± 0.18 |  74.00 ± 2.00 |                  |                  |                  |
| qwen-local | pp2048 @ d32768 | 1260.36 ± 69.26 |               |  1874.23 ± 89.56 |  1629.86 ± 89.56 |  1874.25 ± 89.56 |
| qwen-local |  tg256 @ d32768 |    57.06 ± 3.76 |  70.00 ± 4.00 |


A significant increase in Time To First Token (TTFT) for long contexts, but if the prefix cache hits, the TTFT (Time to First Token) will be significantly reduced.