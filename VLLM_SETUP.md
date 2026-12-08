# vLLM setup

Installed on: `/media/qarmir-admin/llm`

## Environment

- venv: `/media/qarmir-admin/llm/vllm-venv`
- activation helper: `/media/qarmir-admin/llm/activate-vllm.sh`
- Hugging Face cache: `/media/qarmir-admin/llm/huggingface`
- vLLM cache: `/media/qarmir-admin/llm/vllm-cache`

## Activate

```bash
source /media/qarmir-admin/llm/activate-vllm.sh
```

## Verify

```bash
python - <<'PY'
import torch, vllm
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
print('gpu count', torch.cuda.device_count())
print('vllm', vllm.__version__)
PY
```

## Example OpenAI-compatible server

Replace the model with the one you want to serve:

```bash
source /media/qarmir-admin/llm/activate-vllm.sh
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1
```

For both RTX 3090 GPUs, use `--tensor-parallel-size 2` if the model supports it and you want to split across both cards.
