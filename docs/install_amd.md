# AMD ROCm installation (WIP)

AMD support is experimental and remains a work in progress. See the
[AMD Support roadmap](https://github.com/FlashML-org/FreeToken/issues/541) for
the current integration and qualification status.

## Requirements

- Linux x86_64
- AMD RDNA3/RDNA4 GPU (`gfx1100`-`gfx1103`, `gfx1200`, or `gfx1201`)
- A ROCm SDK with HIP headers and `libamdhip64`
- Python >= 3.11

## Install from source

This fork runs AMD's PyTorch 2.13 / ROCm 7.14 stack on the R9700; it replaced
the PyTorch 2.11 / ROCm 7.14 stack on 2026-12-07. The upstream CUDA acceleration
extra requires PyTorch 2.14.1. The official Torch 2.14.1 / ROCm 7.2 stack aborted
during a bounded MXFP4 prefill test on this machine; the same source and inputs
passed with the AMD stack.
Keep runtime upgrades isolated until GPU validation passes.

```bash
uv venv --python 3.12
export PYTORCH_ROCM_ARCH=gfx1201 FREETOKEN_ROCM_ARCH=gfx1201
uv pip install --index https://repo.amd.com/rocm/whl-multi-arch/ \
  --index-strategy unsafe-best-match -c scripts/rocm/constraints.txt \
  "torch[device-gfx1201]" torchvision amd-torchvision-device-gfx1201 rocm-sdk-devel
uv pip install --no-build-isolation --no-sources \
  --index https://repo.amd.com/rocm/whl-multi-arch/ \
  --index-strategy unsafe-best-match -c scripts/rocm/constraints.txt -e .
```

Set `ROCM_HOME` if the SDK is outside `/opt/rocm`. Build isolation is disabled
so the extensions link against the installed ROCm PyTorch. The constraints and
`--no-sources` prevent the project's CUDA-only uv index from replacing it.
PyTorch supplies its matching Triton distribution. The AMD 7.14 package is
named `triton`; the rejected official 7.2 stack uses `triton-rocm`.
Do not co-install distributions that own the same `triton` module. The retained
`constraints-torch214.txt` and `excludes.txt` describe the rejected experimental
stack only; they are not the serving defaults.
Use a disk-backed `UV_CACHE_DIR` when downloading large wheels; a RAM-backed
`/tmp` cache competes with model weights for host memory.

Set both architecture variables to `gfx1200` for RX 9060 family GPUs, or to the
actual target reported by `rocminfo`.

## Optional kernel backends

FreeToken's FlashInfer, `sgl_kernel`, and vLLM kernel integrations are CUDA-only.
On ROCm, these paths use the built-in fallbacks; do not install the `[accel]`,
`[fi]`, or `[sgl]` extras. Forcing `--attention-backend fi`, `fa`, or `trtllm`,
or NVFP4 Marlin/b12x (e.g. `--quant-backend moe.nvfp4=marlin` or
`--quant-backend moe.nvfp4=b12x`), fails with a ROCm-specific error.

## CPU and hybrid MoE

`--moe-strategy cpu`, `hybrid` and `--moe-cpu-layers` sync the GPU with the CPU
expert pool through HIP stream memory operations. ROCm 10 records them into CUDA
graphs itself; on ROCm 7.14, which does not, FreeToken adds the graph nodes
explicitly. When the startup probe of that path fails, CUDA graph capture stops
with an error; run those strategies with `--cuda-graph-max-bs 0`.
