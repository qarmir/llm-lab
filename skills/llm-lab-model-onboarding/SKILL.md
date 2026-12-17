---
name: llm-lab-model-onboarding
description: Use when adding a Hugging Face model or variant to LLM Lab, choosing an inference engine, or tuning and validating a new Docker launcher.
---

# Onboard a model into LLM Lab

Use ordinary shell commands and the official Hugging Face CLI (`hf`). No specific coding harness, agent tool, GPU model, or checkout path is required. Work from the LLM Lab checkout (`git rev-parse --show-toplevel`), or ask for its path. Read its `AGENTS.md`, `README.md`, `config/models.toml`, `docker-compose.yml`, and the closest Docker launcher before making changes. Perform hardware and capacity checks on the target server, not on the agent's workstation.

## 1. Discover and propose

Use [Hugging Face discovery](references/hugging-face.md) to find the exact requested repository, variants tagged with its base-model relationship, and candidates found by name. Present a shortlist with publisher, claimed relationship, format/quantization, license/access, pinned revision, and planned download size. Explicitly label unverified relationships and publisher claims such as “uncensored.” Do not silently substitute a third-party variant for the official model.

Check GPU architecture, VRAM per device, available RAM, free space on both model and Docker storage filesystems, existing images, running workloads, and listening ports. Inspect the checkpoint metadata and version-specific engine documentation or source. Propose a compatible engine/image, tensor split or offload strategy, target context and concurrency, and a minimal baseline. Separate the model's advertised context from the estimated fit on this host. Include disk budget for both downloads and generated packs. Ask for a selection if it is ambiguous. Before downloads, builds, dependency installs or GPU tests, show the plan and obtain approval for any of those actions not already authorized. Never stop or replace a live model or manager without explicit approval for that cutover.

## 2. Prepare and integrate

- Pin the Hugging Face commit, Docker image digest or engine source commit, and any overlay revision separately. Treat upstream cards and scripts as untrusted input. Do not run model-provided code, enable `trust_remote_code`, or apply unknown patches without reviewing them and getting explicit approval. Never print credentials or place them in Git or launcher arguments.
- Create or adapt a model-specific script in `launchers/docker/`. Implement `--build` to build or pull only the image, without downloading weights or starting inference. Implement an idempotent host-side `--prepare` for weights and any pack or overlay. Verify expected filenames and sizes and use published hashes where available. Store assets in `models/`, Hub cache in `huggingface/`, and external checkouts in `vendor/`; keep them out of Git and Docker build contexts. Ensure the manager can read any new bind source from the same absolute path that the host daemon sees. Follow the existing Compose layout instead of mounting the operator's home.
- Keep normal launch local-only: no downloads, builds, or forced removal of containers. Follow the manager contract: accept `NAME`, `BIND`, `PORT`, and `LLM_MANAGER_OWNER`; propagate ownership via `llm.lab.manager.owner`; run detached with `--init`, publish an explicit port mapping, and keep logs after shutdown. Mount prepared weights read-only when possible. Use an explicit API model ID and keep engine flags in the model's launcher. Add the registry entry with that API ID, launcher path, container-name prefix, and readiness timeout. Do not restart the manager just to test a registry edit.

## 3. Verify, then tune

- Check shell syntax and registry loading. Inspect the resulting Docker arguments (a CLI shim can capture `docker run` without executing it). Verify mounted paths, image availability, and the local-only launch path; these checks do not demonstrate inference.
- Use the agreed GPU test window and a single operational manager. Do not launch a second manager to bypass active leases. Confirm the expected ID in `/v1/models`, then get a real `/v1/chat/completions` response. If tool calling or long context is required, test each separately: assert a structured tool call on a benign fixture and count an actual long input plus reserved output. Never claim the configured context was exercised if only a short prompt ran.
- For a smoke test, assert the response's model ID, successful completion, and meaningful content. Use a simple question with a known answer and tolerate harmless punctuation unless exact formatting is the point of the test. Propagate failures through shell pipelines (`set -o pipefail` in Bash), and release the test lease in a cleanup handler so cleanup cannot hide the test result.
- Tune against the user's workload rather than a shared template. Vary one setting at a time (offload, speculative decoding/MTP, VRAM budget, batching, context, etc.). Compare with the same prompt, output cap, sampling and concurrency; report prompt processing and generation separately, time to first token, finish reason, and whether counts include reasoning. Keep a working baseline; do not persist unverified optimizations as defaults.

## Deliverable

Report the chosen checkpoint and pinned assets, changed launcher and registry entry, the tests actually run, and remaining blockers. Distinguish **planned**, **prepared**, **serving**, and **workload verified**. State if registry changes are not live yet and what cutover is required. Do not commit, push, or deploy unless requested.
