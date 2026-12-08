# LLM Lab

LLM Lab is a self-hosted toolkit for running and switching between local language models on a shared GPU host. It gives coding agents, benchmark harnesses, and other clients a stable OpenAI-compatible endpoint, so they can use different models without managing containers or changing endpoint URLs.

Use the web UI or control API to select a model and check when it's ready. The manager serves one model at a time, and clients can take out a temporary lease to prevent a model switch in the middle of a run. The repository also includes launchers and local evaluation scripts for comparing models on the same hardware.

## Add a model with a coding agent

[LLM Lab Model Onboarding](skills/llm-lab-model-onboarding/SKILL.md) is a portable Agent Skill for discovering Hugging Face variants, selecting an inference engine, and preparing, tuning, and validating a model-specific Docker launcher. Copy or symlink the entire `skills/llm-lab-model-onboarding/` directory into your harness's skill discovery path. If your harness does not load skills, ask the agent to read `SKILL.md` directly.

Example request: “Use `llm-lab-model-onboarding` to add `publisher/model` to this checkout. Compare the official weights and available quantizations and show me the plan before downloading anything or stopping a running service.”

## Repository layout

- `launchers/docker/`: Docker-based model launchers. Each script defines its own image, model, and runtime settings.
- `launchers/standalone/`: native launchers for manual runs, including the vLLM activation helper.
- `llm-evals/`: local benchmarks and their configurations.
- `gpu-fan-controller/`: GPU fan controller and systemd unit. `gpu-fan-test.py` is the standalone fan test.
- `docs/`: setup notes, including [standalone vLLM setup](docs/vllm-setup.md).
- `model_manager/` and `config/models.toml`: single-slot Docker model manager and its model allowlist.

Runtime data stays outside Git: `models/` holds weights and prepared packs, `huggingface/` holds the Hub cache, and `vendor/` holds external engine or overlay checkouts. Python environments and other local caches also stay outside Git. The upstream checkouts of `llama.cpp` and `needle-in-a-haystack` remain independent repositories.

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

## Docker Compose

On a fresh host, prepare Inkling before starting Compose (requires Git, Docker, Python 3.11+, and the Hugging Face `hf` CLI for a download):

```sh
bash launchers/docker/inkling-2-mini.sh --prepare
```

This prepares the pinned overlay in `vendor/inkling-vllm-3090/`, weights in `models/Inkling-2-Mini-W4A16/`, and the pinned vLLM image. It does not start inference. The weights download is about 16 GiB; the image also needs space on the Docker storage filesystem.

On the lab host, run from `/mnt/llm`:

```sh
docker compose up -d --build
docker compose ps
```

Docker Compose and Buildx are required to build the images. If the images are already built, use `docker compose up -d --no-build`. Stop the manually launched manager and UI first so that ports `8001` and `8080` are free. If a model is still serving, finish its runs and stop it before switching managers: the new manager does not inherit leases or ownership of existing model containers.

The UI listens on `0.0.0.0:8080`, the control API on `0.0.0.0:8001`, and models publish `0.0.0.0:8000` when requested. Compose starts only the manager and UI. The manager uses the host Docker socket to launch sibling inference containers; `docker compose down` does not stop those inference containers. Prepare inference images and weights separately on the host. The Compose build contexts exclude weights and caches.

The defaults match the lab host. Override `LAB_UID`, `LAB_GID`, and `DOCKER_SOCKET_GID` if the local account or Docker socket group differs. The manager mounts `/mnt/llm/models`, `/mnt/llm/huggingface`, and `/mnt/llm/vendor/inkling-vllm-3090` read-only at the same paths as on the host. It does not mount the host home directory. Compose uses fixed service ports to avoid accidentally starting a parallel manager on the same GPUs.

## Web UI without Compose

With the model manager running, build and start the React/TypeScript UI:

```sh
cd ui
npm ci
npm run build
npm start
```

Open `http://<lab-host>:8080`. The production server binds to `0.0.0.0:8080` and forwards the UI's requests to the local manager and inference API. It does not require a key or modify the manager. The UI shows the active model and context size, and can acquire, renew, or release a lease. A lease is restored on reload in the same tab; use **Release lease** to release it explicitly, or it expires after its TTL.

Run UI tests with `npm test` in `ui/`.
