"""Opt-in benchmark plugin: retain pre-sampling logits without editing the engine."""
import hashlib
import json
import os
from pathlib import Path


def install_hooks(llm_class, sampler_class, output, max_bytes=512 << 20):
    original_generate, original_sample = llm_class.generate, sampler_class.sample
    state = {"active": False, "rows": [], "tokens": [], "bytes": 0, "requests": []}
    output = Path(output)

    def sample(self, logits, args):
        if state["active"]:
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise ValueError("logit capture requires single-stream batches")
            size = logits.numel() * logits.element_size()
            if state["bytes"] + size > max_bytes:
                raise ValueError("logit capture byte budget exceeded")
            state["rows"].append(logits.detach().to("cpu", copy=True))
            state["bytes"] += size
        tokens = original_sample(self, logits, args)
        if state["active"]:
            state["tokens"].extend(tokens.detach().cpu().flatten().tolist())
        return tokens

    def generate(self, prompts, sampling_params, *args, **kwargs):
        import torch
        if state["active"] or len(prompts) != 1:
            raise ValueError("logit capture requires one non-nested request")
        state.update(active=True, rows=[], tokens=[], bytes=0)
        try:
            result = original_generate(self, prompts, sampling_params, *args, **kwargs)
            emitted = result[0]["token_ids"]
            sampled = state["tokens"]
            if sampled != emitted:
                if not (len(sampled) == len(emitted) + 1 and sampled[:-1] == emitted
                        and sampled[-1] in self.eos_token_ids):
                    raise ValueError("captured sampler tokens differ from emitted tokens")
            if not emitted or len(state["rows"]) != len(sampled):
                raise ValueError("incomplete per-token logit capture")
            path = output.with_name(output.stem + f'-request-{len(state["requests"]):03d}.pt')
            logits = torch.cat(state["rows"][:len(emitted)], dim=0)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite captured model logits")
            torch.save({"logits": logits, "tokens": torch.tensor(emitted, dtype=torch.int64)}, path)
            state["requests"].append({"file": str(path), "shape": list(logits.shape),
                "dtype": str(logits.dtype), "input_sha256": hashlib.sha256(
                    json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
                "terminal_eos_excluded": len(sampled) != len(emitted)})
            output.write_text(json.dumps({"requests": state["requests"],
                "timings_valid": False, "capture": "pre-sampling logits for every emitted token"}, indent=2))
            return result
        finally:
            state.update(active=False, rows=[], tokens=[], bytes=0)

    llm_class.generate, sampler_class.sample = generate, sample

    def restore():
        llm_class.generate, sampler_class.sample = original_generate, original_sample

    return restore


def install():
    from kernel_inference.engine.sample import Sampler
    from kernel_inference.llm import LLM
    install_hooks(LLM, Sampler, os.environ["RESEARCH_CAPTURE_MANIFEST"])
