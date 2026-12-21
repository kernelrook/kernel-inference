# Install

AMD users: see the [AMD ROCm installation guide (WIP)](install_amd.md).

## Requirements

- Linux x86_64, NVIDIA GPU, driver r580+ (CUDA 13)
- Python >= 3.11, with [uv](https://docs.astral.sh/uv/) recommended (plain
  `pip` + `venv` works too)

## Install from source

```bash
git clone https://github.com/kernelrook/kernel-inference.git && cd kernel-inference
uv venv && source .venv/bin/activate
uv pip install -e ".[accel]"
```

## Verify

```bash
source .venv/bin/activate
ki --version
ki serve --model ~/path/to/Qwen3.6-35B-A3B
curl http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.6-35B-A3B","messages":[{"role":"user","content":"hi"}]}'
```

Then head to [quickstart.md](quickstart.md).
