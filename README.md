# Qwen4-35B-A3B FP8 on one NVIDIA DGX Spark

Serve the official **Qwen/Qwen4-35B-A3B-FP8** checkpoint with SGLang and RadixArk DFlash2 on one GB10. The OpenAI-compatible API advertises **Qwen4-35B-A3B** on port **8898**. The model, drafter and Linux ARM64 SGLang image are pinned. [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang Spark cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B#hw=dgx-spark&variant=35b-a3b&quant=fp8&strategy=dflash2)

## Hardware and serving configuration

DGX Spark combines a 20-core Arm CPU and a Blackwell GB10 GPU with one 128 GB unified memory pool. Model weights, page cache, attention state, compilation and co-resident services compete for that memory. This recipe uses one tensor-parallel rank. The test host ran NVIDIA driver 595.99.02 alongside Qwen3-Embedding-0.6B.

Qwen4 alternates three Gated DeltaNet layers with one sparse attention layer in each of ten groups. Each token activates about 3B of the 35B language-model parameters. The checkpoint also includes the vision encoder and a large n-gram embedding table. The 33 target weight shards occupy 56.0 GiB. The five-layer DFlash2 drafter proposes seven tokens per verification step.

| Setting | Verified configuration |
| --- | --- |
| Native context per request | 1,048,576 tokens |
| Shared target cache | 1,052,672 token slots, BF16 keys and values, 10.04 GiB each |
| Concurrency | Up to eight running requests sharing the cache |
| Prefill | Chunks of 2,048 tokens, eager execution |
| Decode | Target and draft verification graphs captured for batch sizes 1–8 |
| Draft cache and QSA index | BF16 draft KV, FP8 compressed sparse-attention index |
| N-gram table | NVMe-backed mapping, 6 GiB resident-set budget |

The NVMe-backed table and the cap of 48 Mamba cache slots leave room for vision, tool calls and decode graphs. A pinned n-gram table with 8,192-token prefill graph capture stalled during allocation on this host. File-backed weights and compiled kernels persist in the Compose volume. [SGLang n-gram storage implementation](https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/srt/models/qwen4_exp_ple_table.py)

## Operation

Install Docker with Compose, NVIDIA GPU support and the Hugging Face CLI. Create a mode-600 shell-compatible `.env` and set `LLM_API_KEY` to the existing Spark inference key. Use the Spark’s private interface address for `BIND_HOST` when clients connect remotely. The example binds to loopback.

```sh
install -m 600 .env.example .env
# Set LLM_API_KEY and BIND_HOST in .env before starting.
./start.sh
docker compose ps
```

`HF_CACHE_DIRECTORY` is the same Hugging Face root used by the other Qwen recipes. On Sparky it is `/home/developer/.cache/huggingface`. Startup fetches missing files and reuses complete snapshots. `MODEL_ID` identifies the pinned checkpoint. The familiar `GPU_MEMORY_UTILIZATION`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS` and `MAX_NUM_BATCHED_TOKENS` names configure SGLang’s static memory fraction, context limit, running requests and prefill chunk size.

Wait for `qwen4-35b-a3b-fp8-spark-qwen4-1` to become healthy. After loading the trusted local settings, check the served name and run the included benchmark.

```sh
set -a
. ./.env
set +a
curl -fsS -H "Authorization: Bearer ${LLM_API_KEY}" "http://${BIND_HOST}:${PORT}/v1/models"
python3 benchmark.py
```

Run `./stop.sh` to stop Qwen4. Its model cache, SGLang volume and the separate embedding service are preserved. Run `./start.sh` again after stopping the service or rebooting the host.

## Measurements on Sparky

On 4 December 2026 the API returned the configured model ID and full native context. SGLang reported 1,052,672 allocated token slots and eight request slots. A retrieval probe returned the exact random reference from a **24,626-token** prompt. This is the longest retrieval request measured by the tests below.

| Streamed workload | Result |
| --- | --- |
| Single 58-token prompt with concurrent client traffic | 768 output tokens, 0 reasoning tokens, stopped at the output cap |
| First content delta | 0.665 s |
| Elapsed time | 45.759 s |
| End-to-end output rate | 16.78 tokens/s |
| Estimated rate after the first delta | 17.01 tokens/s |

These are one client's measurements under shared load. Run `benchmark.py` on an idle endpoint to measure isolated performance. The script records usage, finish reason and wall-clock timings.

A 448 × 448 synthetic image produced the correct color and 196 reported image tokens. Required tool choice returned the expected function and integer argument. Automatic choice also worked with thinking enabled. With thinking disabled, automatic choice sometimes produced plain text or an invented lookup result. Clients that require a tool result should verify the returned call. The separate embedder returned a 1,024-dimensional vector after reboot.
