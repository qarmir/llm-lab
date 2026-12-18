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
- `install.sh`: combined installer for the fan controller and the Docker stack; it delegates to `gpu-fan-controller/install.sh` and `scripts/install-docker-nvidia.sh`.
- `docs/`: setup notes, including [standalone vLLM setup](docs/vllm-setup.md).
- `model_manager/` and `config/models.toml`: single-slot Docker model manager and its model allowlist.

Runtime data stays outside Git: `models/` holds weights and prepared packs, `huggingface/` holds the Hub cache, and `vendor/` holds external engine or overlay checkouts. Python environments and other local caches also stay outside Git. The upstream checkouts of `llama.cpp` and `needle-in-a-haystack` remain independent repositories.

Existing manual commands must use the new launcher paths. For example, inspect the DeepSeek launch configuration without starting a container:

```sh
bash launchers/docker/deepseek-v4.1-flash.sh --print-config
```

## Model manager

From the repository root, run `python3 -m model_manager` (Python 3.11+, access to the local Docker daemon). The control API listens on `0.0.0.0:8001`; the selected model serves its own OpenAI-compatible API on `0.0.0.0:8000`. Model discovery, leases, and inference do not require a key. Prepare weights and images separately before requesting a model.

1. `GET /models` lists registered IDs. Registry keys equal the served `api_id`, so a lease request uses the API model ID directly: `POST /leases` with a JSON body such as `{"model":"Qwen/Qwen3.8-27B-FP8","ttl_seconds":3600}`.
2. Poll `GET /leases/{id}` until `ready` or `failed`. When ready, send inference requests to port `8000` using the returned `api_model_id`. `ready` verifies the selected model's `/v1/models` response; it does not run a generation probe.
3. Renew with `POST /leases/{id}/renew` (same `ttl_seconds` field) or release with `DELETE /leases/{id}`. A lease starts counting down immediately, including during startup. Same-model clients can hold independent leases. A different model gets `409` while the slot is leased or starting.

Releasing the last lease leaves the model running. The next request for a different model stops the previous managed container; stopped containers are retained for `docker logs`. A manually started container on port `8000` is never stopped. Leases and ownership are in memory: after a manager restart, any still-running container from the previous instance is treated as foreign and must be stopped explicitly before switching.

### Capture inference logs for a benchmark

The experiment API is disabled by default (`404` when `LLM_MANAGER_EXPERIMENT_TOKEN` is unset or empty). To enable it, supply a separate, strong, randomly generated URL-safe token in that environment variable before starting the manager. Docker Compose passes it to the manager only; model launchers do not inherit it. Send `Authorization: Bearer <token>` on **both** experiment requests directly to the manager. Missing or invalid credentials return `401` when enabled. Don't put the token in URLs or logs. The manager serves plain HTTP; use a trusted local connection or an encrypted tunnel/proxy for remote requests, and keep the unauthenticated lease API on a trusted network.

1. With a `ready` lease, call `POST /experiments` with `{"lease_id":"<lease-id>"}`. The `201` response contains the experiment `id`, model ID, container ID, and `started_at`.
2. Run the benchmark on the inference API as usual. When all benchmark requests finish, call `POST /experiments/{id}/finish` on the manager. The `200` response adds `ended_at`, `logs` (timestamped Docker stdout and stderr as one UTF-8 string), and `truncated`. Times are Unix seconds with nanosecond precision, encoded as strings.
3. Save the response with the benchmark results, then release the lease. Keep the lease valid during the run if the model must not switch. Finishing neither releases nor renews it.

The first authorized finish call fixes the end time, even if its log read fails or is rejected as busy. Retry the same ID to read the same window from the original container, including after lease release or a model switch, while both the capture record and the Docker logs still exist. The manager allows two concurrent finish responses, from reading logs through encoding and sending the response. Excess requests return `429` without waiting for a slot. Log reads and socket writes time out; the response includes at most the first 4 MiB of raw log bytes (`truncated: true` if more was returned by Docker).

The shared token grants one privileged role, not separate identities or quotas. The inference slot allows only one unfinished capture backed by a live, ready lease. Another start returns `409`, even with a different lease. Fixing the end time frees the capture slot. Releasing the lease or letting it expire or fail also frees the slot without deleting the record or preventing a later finish.

There is no database or log archive. In-memory history holds at most 256 records, each for up to 24 hours from creation or until restart. When a new capture needs room, the manager evicts the oldest-created finished record first, or the oldest-created abandoned record (an unfinished capture without a live, ready lease) if none are finished. Finishing an expired or evicted record returns `404`.

This is a time-window capture of the whole container, not per-request tracing: logs can include other clients' traffic or other sensitive data. Use a quiet slot for an isolated benchmark and restrict access to both the token and any saved logs.

Run the tests with `python3 -m unittest discover -s tests -v`.

## Docker Compose

### Install Docker on a new GPU VM

On Ubuntu 24.04 (amd64), use [`scripts/install-docker-nvidia.sh`](scripts/install-docker-nvidia.sh) to reproduce the lab host's Docker Engine, Compose, Buildx, and NVIDIA Container Toolkit installation. The script uses Ubuntu's APT repositories (`main` and `universe`, including `noble-updates`) and NVIDIA's stable APT repository. It installs exact package versions and registers the `nvidia` runtime with Docker. It does not install the NVIDIA driver or change GPU passthrough settings.

With the guest NVIDIA driver working (`nvidia-smi`), run from the repository root:

```sh
bash scripts/install-docker-nvidia.sh --print-config
sudo bash scripts/install-docker-nvidia.sh
sudo docker run --rm --gpus all ubuntu:24.04 nvidia-smi
```

`--print-config` shows the requested package versions and NVIDIA APT source without making changes. The installer exits if the local Docker daemon has running containers or APT cannot resolve the exact versions. The last command pulls a small Ubuntu image and checks that the container can see the GPUs. To run Docker without `sudo`, grant your account access to the local Docker socket before running the launchers.

To install the fan controller and the Docker stack in one go, run `sudo bash install.sh` from the repository root; it runs `gpu-fan-controller/install.sh` first, then this script, and fails fast if running containers would block the Docker step. `bash install.sh --help` lists the options (`--start`, `--enable`, `--skip-fan`, `--skip-docker`).

### Prepare inference images

From the repository root, run `bash launchers/docker/<launcher>.sh --build` for each model you plan to serve. `--build` builds the local engine image or pulls the launcher’s prebuilt image from its registry. It does not download model weights, prepare weight packs, or start inference. For example:

```sh
bash launchers/docker/deepseek-v4.1-flash-1214-ud-q3-k-xl.sh --build
bash launchers/docker/swift-qwen4-strata-q5-k-xl.sh --build
bash launchers/docker/qwen3.8-27B-FP8-docker.sh --build
```

Qwen4 Strata and all Swift Qwen4 Strata variants share one engine image. If the weights or packs are missing, use the launcher’s `--prepare` mode where available. The Qwen3.8 FP8 launcher expects its weights in `huggingface/`.

### Prepare and start LLM Lab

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
