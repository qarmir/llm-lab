# LLM Lab

Local model launchers, evaluation scripts, and host utilities.

- `launchers/docker/`: Docker-based model launchers. Each script defines its own image, model, and runtime settings.
- `launchers/standalone/`: native launchers for manual runs, including the vLLM activation helper.
- `llm-evals/`: local benchmarks and their configurations.
- `gpu-fan-controller/`: GPU fan controller and systemd unit. `gpu-fan-test.py` is the standalone fan test.
- `docs/`: setup notes, including [standalone vLLM setup](docs/vllm-setup.md).
- `model_manager/` and `config/models.toml`: single-slot Docker model manager and its model allowlist.

Runtime data stays outside Git: keep `models/`, `huggingface/`, local caches, and Python environments in their existing locations. The upstream checkouts of `llama.cpp` and `needle-in-a-haystack` remain independent repositories.

Existing manual commands must use the new launcher paths. For example, inspect the DeepSeek launch configuration without starting a container:

```sh
bash launchers/docker/deepseek-v4.1-flash.sh --print-config
```

## Model manager

From the repository root, run `python3 -m model_manager` (Python 3.11+, access to the local Docker daemon). The control API listens on `0.0.0.0:8001`; the selected model serves its own OpenAI-compatible API on `0.0.0.0:8000`. Neither requires a key. Prepare weights and images separately before requesting a model.

1. `GET /models` lists registered IDs. Request a lease with `POST /leases` and a JSON body such as `{"model":"qwen3.8-27b-fp8","ttl_seconds":3600}`.
2. Poll `GET /leases/{id}` until `ready` or `failed`. When ready, send inference requests to port `8000` using the returned `api_model_id`. `ready` verifies the selected model's `/v1/models` response; it does not run a generation probe.
3. Renew with `POST /leases/{id}/renew` (same `ttl_seconds` field) or release with `DELETE /leases/{id}`. A lease starts counting down immediately, including during startup. Same-model clients can hold independent leases. A different model gets `409` while the slot is leased or starting.

Releasing the last lease leaves the model running. The next request for a different model stops the previous managed container; stopped containers are retained for `docker logs`. A manually started container on port `8000` is never stopped. Leases and ownership are in memory: after a manager restart, any still-running container from the previous instance is treated as foreign and must be stopped explicitly before switching.

Run the tests with `python3 -m unittest discover -s tests -v`.
