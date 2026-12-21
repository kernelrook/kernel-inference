"""Build an untrained Qwen4Exp shadow predictor from the checkpoint's routers."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from kernel_inference.moe.qwen4_predictor import Qwen4Predictor


def build(model, output):
    model = Path(model).resolve()
    config_bytes = (model / 'config.json').read_bytes()
    config = json.loads(config_bytes)
    text = config.get('text_config', config)
    if config.get('model_type') not in ('qwen4_exp', 'qwen4_exp_text'):
        raise ValueError('Expected a Qwen4Exp checkpoint')
    index_bytes = (model / 'model.safetensors.index.json').read_bytes()
    mapping = json.loads(index_bytes)['weight_map']
    weights, hashes = [], []
    for layer in range(text['num_hidden_layers']):
        names = [f'{prefix}.layers.{layer}.mlp.gate.weight'
                 for prefix in ('model.language_model', 'model')]
        name = next((name for name in names if name in mapping), None)
        if name is None:
            raise ValueError(f'Missing router weight for layer {layer}')
        with safe_open(model / mapping[name], framework='pt', device='cpu') as shard:
            weight = shard.get_tensor(name).float()
        if weight.shape != (text['num_experts'], text['hidden_size']) or not torch.isfinite(weight).all():
            raise ValueError(f'Invalid router weight for layer {layer}')
        hashes.append(hashlib.sha256(weight.numpy().tobytes()).hexdigest())
        weights.append(weight)
    state = dict(format_version=1, architecture='warm-router-linear',
        config=dict(hidden_size=text['hidden_size'], num_experts=text['num_experts'],
                    num_layers=text['num_hidden_layers'], correction=False, routing_history=False),
        trace_metadata=dict(model=str(model), capture_location=Qwen4Predictor.capture_location,
                            top_k=text['num_experts_per_tok']),
        state_dict=dict(router_weight=torch.stack(weights),
                        router_bias=torch.zeros(len(weights), text['num_experts'])),
        training=dict(trained=False, method='pre-attention MLP-mixer router initializer',
                      formula='W_pred = W_router; b_pred = 0; MLP mixer applied before attention',
                      config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                      index_sha256=hashlib.sha256(index_bytes).hexdigest(), router_sha256=hashes))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    state = build(args.model, args.output)
    print(json.dumps(dict(output=args.output, config=state['config'], trained=False)))
