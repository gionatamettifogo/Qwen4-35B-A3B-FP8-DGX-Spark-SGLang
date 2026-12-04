"""Time one streamed request against the local recipe, using only the Python standard library."""
import json
import os
import time
import urllib.request

model = "Qwen4-35B-A3B"
base = "http://" + os.environ.get("BIND_HOST", "127.0.0.1") + ":" + os.environ.get("PORT", "8898") + "/v1"
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Explain how a relational database executes a query. Cover indexes, joins, aggregation, and caching, with a worked example of each. Write approximately 800 words."}],
    "temperature": 0,
    "max_tokens": 768,
    "stream": True,
    "stream_options": {"include_usage": True},
    "chat_template_kwargs": {"enable_thinking": False},
}
request = urllib.request.Request(
    base + "/chat/completions", data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_API_KEY"]},
)
start = time.monotonic()
first = usage = finish = None
with urllib.request.urlopen(request, timeout=600) as response:
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            raise RuntimeError(chunk["error"])
        if chunk.get("model") != model:
            raise ValueError("Unexpected served model")
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})
            if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                first = time.monotonic()
            finish = choice.get("finish_reason") or finish
end = time.monotonic()
if first is None or not usage or not finish:
    raise RuntimeError("Stream ended without content, usage, or a finish reason")
tokens = usage["completion_tokens"]
print(json.dumps({
    "model": model, "usage": usage, "finish_reason": finish,
    "time_to_first_delta_s": round(first - start, 3), "elapsed_s": round(end - start, 3),
    "output_tokens_per_s": round(tokens / (end - start), 2),
    "post_first_delta_tokens_per_s_estimate": round((tokens - 1) / (end - first), 2),
}, indent=2))
