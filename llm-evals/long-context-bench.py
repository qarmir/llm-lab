import argparse
import hashlib
import time
import uuid

import requests
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3.8-27B-FP8"

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--sizes", nargs="+", type=int,
                    default=[32000, 64000, 128000, 150000])
parser.add_argument("--output-tokens", type=int, default=512)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(MODEL)

# Generate synthetic technical documents with distinct identifiers.
sections = []
for i in range(12000):
    digest = hashlib.sha256(str(i).encode()).hexdigest()[:16]
    sections.append(
        f"Document {i}, reference {digest}.\n"
        f"Module scheduler_{i % 113} processes asynchronous jobs "
        f"and persists their state in PostgreSQL.\n"
        f"Every transaction requires idempotency, retry handling, "
        f"lease expiration, distributed locking and recovery.\n"
        f"The worker identified by {digest} is responsible for "
        f"validating the transition and writing an audit record.\n"
    )

corpus_tokens = tokenizer.encode(
    "\n".join(sections),
    add_special_tokens=False,
)

for target in args.sizes:
    # Reserve some tokens for chat-template overhead.
    body = tokenizer.decode(
        corpus_tokens[:target - 256],
        skip_special_tokens=True,
    )

    prompt = (
        f"Benchmark nonce: {uuid.uuid4().hex}\n\n"
        "Analyze the following technical documentation. "
        "Summarize the architecture, failure modes, and recovery "
        "mechanisms. Produce a detailed technical analysis.\n\n"
        + body
    )

    messages = [{"role": "user", "content": prompt}]

    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    actual_input = len(
        tokenizer.encode(rendered, add_special_tokens=False)
    )

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": args.output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    print(
        f"\n=== Target: {target:,} | "
        f"Input: {actual_input:,} tokens ===",
        flush=True,
    )

    start = time.perf_counter()
    first = None
    last = None
    output = []
    usage = None

    try:
        with requests.post(
            args.url.rstrip("/") + "/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=(30, 1800),
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue

                if not line.startswith(b"data: "):
                    continue

                data = line[6:].decode("utf-8")

                if data == "[DONE]":
                    break

                import json
                event = json.loads(data)

                if event.get("usage"):
                    usage = event["usage"]
                    if usage:
                        print(f"Server prompt tokens: {usage['prompt_tokens']}")

                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    content = delta.get("content") or ""

                    if content:
                        now = time.perf_counter()

                        if first is None:
                            first = now

                        last = now
                        output.append(content)

        end = time.perf_counter()

        generated = "".join(output)

        output_tokens = (
            usage["completion_tokens"]
            if usage and "completion_tokens" in usage
            else len(tokenizer.encode(
                generated, add_special_tokens=False
            ))
        )

        ttft = first - start if first else None
        decode_time = last - first if first and last else None

        # Exclude the first emitted token from decode TPS.
        tps = (
            (output_tokens - 1) / decode_time
            if decode_time and decode_time > 0
            else 0
        )

        print(f"TTFT:          {ttft:.2f} s" if ttft else
              "TTFT:          N/A")
        print(f"Total time:    {end - start:.2f} s")
        print(f"Output tokens: {output_tokens}")
        print(f"Decode TPS:    {tps:.2f}")
        print(f"Output sample: {generated[:120]!r}")

    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
