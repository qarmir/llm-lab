# Repository Guidelines

## Git and Files

- Track scripts, documentation, tests, and configuration without secrets. Do not add weights, packs, caches, virtual environments, logs, raw benchmark results, or nested Git repositories.
- Stage files explicitly. Before committing, run `git status --short` and `git diff --cached --check`.
- Keep engine versions, weight revisions, and launch settings in the relevant scripts, not in this file.

## Deployment

- Before launching, check available RAM, VRAM, and space on the target disk. Check whether the port is in use and which containers are already running. Before a large download, confirm its size, then verify the downloaded files against the manifest.
- Keep image builds, weight preparation, and service startup separate. The default launcher should work without required arguments or environment variables unless agreed otherwise.
- Start Docker services in detached mode with `--init`. Keep configuration accessible after the launcher exits and logs available after the container stops. Mount weights read-only where possible.
- Do not stop or recreate running services without approval. Do not change the bind address, port, authentication, or weight storage policy unless requested.
- Do not change drivers, hypervisor settings, or disk partitioning as part of a model deployment. Do not pass a host block device into a container to bypass `sudo`.

## Verification

- Run `bash -n` on changed shell scripts. If a script can print its effective configuration, check that output too.
- Confirm readiness with a real API request. A running container, an open port, and a successful short request do not establish that the service can handle its target workload. Verify a claimed long context with a separate long request.
- If startup is slow, check the logs, process state, and disk read activity over time. Do not infer progress from CPU or GPU utilization alone or give an ETA without measurable evidence.
- For benchmarks, report input and output token counts, request settings, and the finish reason. Measure time to first token, prompt processing throughput, and generation throughput separately. State whether the token counts include reasoning tokens.
