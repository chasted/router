# Replaying low load and uneven decode demand

Both workloads enter through one HTTP PD router. The low-load trace sends 20 small requests about 1.4 seconds apart. The uneven trace sends 13 requests across two prefix groups. It alternates 1,792-token and 256-token prompts with long outputs, then sends five 1,280-token probes. Shared chunks preserve prefix affinity. Equal in-flight request counts can therefore represent different KV footprints.

## Run one arm

Start a healthy HTTP PD deployment with the same worker configuration for both arms. Set `ROUTER_URL`, `MODEL` (served model name) and `TOKENIZER` to that deployment. The client needs a version of vLLM that supports the `timed_trace` dataset and `--self-timed`. The command below generates the uneven trace. For the low trace use `--scenario low`. Give each invocation a fresh output directory.

```sh
work=$(mktemp -d)
seed=173
python3 scripts/benchmarks/pd_pressure/decode_trace.py --scenario uneven --seed "$seed" > "$work/requests.jsonl"
PYTHONHASHSEED=0 vllm bench serve --backend openai --endpoint /v1/completions \
  --base-url "$ROUTER_URL" --model "$MODEL" --tokenizer "$TOKENIZER" \
  --dataset-name timed_trace --dataset-path "$work/requests.jsonl" \
  --timed-trace-chunk-hash-size 128 --self-timed --num-prompts "$(wc -l < "$work/requests.jsonl")" \
  --num-warmups 0 --ready-check-timeout-sec 0 --ignore-eos --temperature 0 --seed "$seed" \
  --save-result --save-detailed --result-dir "$work" --result-filename official.json \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99
```

Check health on all four workers, drain prior requests and reset each worker's prefix cache between arms. Send both traces through the same ingress. Use identical seeds and reverse off/on order across pairs. Record all requests, errors, per-arm percentiles, output throughput and committed decode overrides. Averages below are arithmetic means of per-arm p95 values, not pooled request percentiles.

## Historical single-NPU experiment

The hardware run used four worker processes (2P + 2D) sharing one Ascend 910B3, Qwen3-0.6B in BF16, vLLM 0.30.0+empty, vLLM-Ascend 0.30.0, torch_npu 2.10.0.post7, 512 MiB KV per worker, 128 tokens per block, 35 usable blocks, a 32-sequence limit and an experimental CPU-staged KV transfer. Device compute and transport were shared. The tested code was a dirty revision based on `f9cad05ab2551369aa784693b01c3e56b19ca5f3`. Its fit patch SHA-256 was `498e9836c7bcc7dba1431ec381046cd8bcf8542a31bda668393a7eae11b08fed`; the fit router binary SHA-256 was `9edd1ab06591add9461927c1658c37aea71dc97d3d8c73a9662feb5960823bb0`. These measurements predate the community submission. The historical stock comparator used revision `2fb33999be4336af7607a4e2ac42dfa53ad74f36`.

| Comparison | Paired seeds | Requests per arm, all seeds | TTFT p95, ms | End-to-end p95, ms | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low, same binary off → fit | 4 | 80 | 288.070 → 290.618 | 825.584 → 822.776 | 8.768 → 8.762 |
| Uneven, same binary off → fit | 4 | 52 | 7847.692 → 2259.922 | 16366.694 → 14760.277 | 62.016 → 74.187 |
| Uneven, historical stock (absolute 0, relative 1.0) → fit | 2 | 26 | 6428.830 → 3903.600 | 15842 → 16413 | 63.971 → 62.144 |

The fit rule committed zero overrides at low load and nine under uneven load across the four same-binary pairs. The strongest tested stock count setting narrowed the TTFT advantage to 39.28% on two additional seeds. End-to-end p95 rose 3.61% and output throughput fell 2.86% in that comparison. Against the historical stock low-load control at relative threshold 1.5, end-to-end p95 also rose 5.71%. This single-device experiment supports a workload-specific first-token benefit and leaves production isolation, small-sample tail uncertainty and device results on the submitted revision open.

[Per-arm measurements](pd_decode_fit_arms.json) include all 42 completed runs and the two binary hashes used for the main comparison and stock control. Fields include all-client-request p95 values, completed and failed requests, the trace digest, output throughput and committed overrides. Runs labeled `cal`, `dev` and `fitdev` are calibration/development runs. Use `final` for the four paired seeds above. For the independent two-seed comparison, pair `eager` and `new` by seed. The two `bridge` runs measure the newer binary with overrides off.
