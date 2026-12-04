# Qwen4-35B-A3B FP8 on one NVIDIA DGX Spark

Serve the official **Qwen/Qwen4-35B-A3B-FP8** checkpoint with SGLang and RadixArk DFlash2 on one GB10. The OpenAI-compatible API advertises **Qwen4-35B-A3B** on port **8898**. The model, drafter and Linux ARM64 SGLang image are pinned. This is the official **FP8** release: 8-bit floating-point weights, a light quantization format that stays close to BF16 quality — not a heavily quantized 4-bit-style variant. [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [SGLang Spark cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B#hw=dgx-spark&variant=35b-a3b&quant=fp8&strategy=dflash2)

## Quick start

On an ARM64 DGX Spark with Docker Compose, NVIDIA Container Toolkit and the Hugging Face CLI installed, clone the recipe and create a private configuration file.

```sh
git clone https://github.com/gionatamettifogo/Qwen4-35B-A3B-FP8-DGX-Spark-SGLang.git
cd Qwen4-35B-A3B-FP8-DGX-Spark-SGLang
install -m 600 .env.example .env
```

Set `LLM_API_KEY` in `.env`. To reuse an existing Qwen deployment, use its inference key and point `HF_CACHE_DIRECTORY` at its Hugging Face cache root. The example uses `$HOME/.cache/huggingface` and binds to loopback. For remote clients, set `BIND_HOST` to an address assigned to the Spark’s private network interface.

```sh
./start.sh
docker compose ps
```

Startup fetches the pinned snapshots, creates the file-backed embedding table on local storage, and warms the target and draft graphs. Once Compose reports `healthy`, use `http://<BIND_HOST>:8898/v1` as the OpenAI base URL and `Qwen4-35B-A3B` as the model. To send a request from the Spark itself, load your local settings and send the request.

```sh
set -a
. ./.env
set +a
curl -fsS "http://${BIND_HOST}:${PORT}/v1/chat/completions" \
  -H "Authorization: Bearer ${LLM_API_KEY}" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"What is 19 + 23?"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":32}'
```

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

The NVMe-backed table and the cap of 48 Mamba cache slots leave room for vision, tool calls and decode graphs. A pinned n-gram table with 8,192-token prefill graph capture stalled during allocation on this host. The Compose volume retains the NVMe-backed n-gram table and compiled kernels. The original target and draft checkpoints stay in the shared Hugging Face cache. [SGLang n-gram storage implementation](https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/srt/models/qwen4_exp_ple_table.py)

## Operating the service

| Command | Purpose |
| --- | --- |
| `docker compose ps` | Check readiness of `qwen4-35b-a3b-fp8-spark-qwen4-1` |
| `docker compose logs --tail 50 -f qwen4` | Follow weight loading, cache allocation and graph warm-up |
| `python3 benchmark.py` | Time a streamed generation after exporting the local settings above |
| `./stop.sh` | Stop Qwen4 and preserve the checkpoints and compiled kernels |
| `./start.sh` | Start the cached recipe after stopping it or rebooting |

`GPU_MEMORY_UTILIZATION` sets SGLang’s static memory fraction. `MAX_MODEL_LEN` sets the combined input and output limit per request. `MAX_NUM_SEQS` sets the concurrent request limit, and `MAX_NUM_BATCHED_TOKENS` sets the prefill chunk size. Each request shares the cache with the other running requests.

## Measurements on a single DGX Spark

![sparkDash showing the Qwen4-35B-A3B FP8 endpoint at 260.8 decode tok/s on the DGX Spark](images/sparkdash-decode-260.png)

sparkDash during a decode run on 4 December 2026: **260.8 decode tok/s** (session average 152 tok/s), all eight request slots busy, full 1,048,576-token context.

On 4 December 2026 the API returned the configured model ID and full native context. SGLang reported 1,052,672 allocated token slots and eight request slots. A retrieval probe returned the exact random reference from a **24,626-token** prompt. This is the longest retrieval request measured by the tests below.

| Streamed workload | Result |
| --- | --- |
| Single 58-token prompt with concurrent client traffic | 768 output tokens, 0 reasoning tokens, stopped at the output cap |
| First content delta | 0.665 s |
| Elapsed time | 45.759 s |
| End-to-end output rate | 16.78 tokens/s |
| Estimated rate after the first delta | 17.01 tokens/s |

These are one client's measurements under shared load. Run `benchmark.py` on an idle endpoint to measure isolated performance. The script records usage, finish reason and wall-clock timings.

A 448 × 448 synthetic image produced the correct color and 196 reported image tokens. Required tool choice returned the expected function and integer argument. Automatic choice also worked with thinking enabled. With thinking disabled, automatic choice sometimes produced plain text or an invented lookup result. Clients that require a tool result should verify the returned call. An independent request to the co-resident Qwen3-Embedding-0.6B service returned a 1,024-dimensional vector.
