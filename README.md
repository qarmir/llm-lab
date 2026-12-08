# LLM Lab

Local model launchers, evaluation scripts, and host utilities.

- `launchers/docker/`: Docker-based model launchers. Each script defines its own image, model, and runtime settings.
- `launchers/standalone/`: native launchers for manual runs, including the vLLM activation helper.
- `llm-evals/`: local benchmarks and their configurations.
- `gpu-fan-controller/`: GPU fan controller and systemd unit. `gpu-fan-test.py` is the standalone fan test.
- `docs/`: setup notes, including [standalone vLLM setup](docs/vllm-setup.md).

Runtime data stays outside Git: keep `models/`, `huggingface/`, local caches, and Python environments in their existing locations. The upstream checkouts of `llama.cpp` and `needle-in-a-haystack` remain independent repositories.

Existing manual commands must use the new launcher paths. For example, inspect the DeepSeek launch configuration without starting a container:

```sh
bash launchers/docker/deepseek-v4.1-flash.sh --print-config
```
