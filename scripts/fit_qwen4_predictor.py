"""Fit a Qwen4Exp predictor correction from decode traces and report held-out recall.

The correction is ridge regression from the forecast input to the logit residual
``W_router @ router_input - W_router @ forecast_input``. It folds into the
predictor weight and bias, so runtime cost is unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def load(folders, prefix):
    files = sorted(path for folder in folders for path in Path(folder).glob(f'{prefix}-*.pt'))
    if not files:
        raise ValueError(f'No {prefix} traces in {folders}')
    return files, [torch.load(path, weights_only=True) for path in files]


def layer_data(traces, layer):
    forecast = torch.cat([t['forecast'][:, layer] for t in traces]).float()
    router = torch.cat([t['router'][:, layer] for t in traces]).float()
    return forecast, router, torch.cat([t['ids'][:, layer] for t in traces]).long()


def recall(scores, ids, k):
    top = scores.topk(k, dim=-1).indices
    return (top.unsqueeze(-1) == ids.unsqueeze(-2)).any(-2).float().mean().item()


def fit_layer(forecast, residual, ridge):
    mean_x, mean_y = forecast.mean(0), residual.mean(0)
    x, y = forecast - mean_x, residual - mean_y
    gram = x.T @ x
    gram.diagonal().add_(ridge * gram.diagonal().mean())
    delta = torch.linalg.solve(gram, x.T @ y).T
    return delta, mean_y - delta @ mean_x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initializer', default='results/qwen3.8-predictor/initializer.pt')
    parser.add_argument('--trace', action='append', required=True, help='trace folder; repeatable')
    parser.add_argument('--output', required=True)
    parser.add_argument('--ridges', default='0.1,0.3,1,3')
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    state = torch.load(args.initializer, map_location='cpu', weights_only=True)
    if state['training'].get('trained', True):
        raise ValueError('Fit from the untrained router initializer')
    router = state['state_dict']['router_weight'].float()
    layers, experts, _ = router.shape
    k = state['trace_metadata']['top_k']
    train_files, train = load(args.trace, 'train')
    _, held = load(args.trace, 'eval')
    # Ridge strength is chosen per layer on held-back training prompts, never on the eval prompts.
    split = max(1, len(train) // 5)
    fit, tune = train[:-split], train[-split:]
    ridges = [float(v) for v in args.ridges.split(',')]
    weights, biases, choices = torch.empty_like(router), torch.zeros(layers, experts), []
    baseline, corrected = [], []
    for layer in range(layers):
        w = router[layer]
        forecast, router_in, _ = layer_data(fit, layer)
        tune_forecast, _, tune_ids = layer_data(tune, layer)
        residual = (router_in - forecast) @ w.T
        best = (recall(tune_forecast @ w.T, tune_ids, k), None)
        for ridge in ridges:
            delta, bias = fit_layer(forecast, residual, ridge)
            value = recall(tune_forecast @ (w + delta).T + bias, tune_ids, k)
            if value > best[0] + 1e-9:
                best = (value, ridge)
        ridge = best[1]
        forecast, router_in, _ = layer_data(train, layer)
        weights[layer] = w
        if ridge is not None:
            delta, biases[layer] = fit_layer(forecast, (router_in - forecast) @ w.T, ridge)
            weights[layer] += delta
        held_forecast, _, held_ids = layer_data(held, layer)
        baseline.append(recall(held_forecast @ w.T, held_ids, k))
        corrected.append(recall(held_forecast @ weights[layer].T + biases[layer], held_ids, k))
        choices.append(dict(layer=layer, ridge=ridge, tune_recall=best[0],
                            held_out_baseline=baseline[-1], held_out_corrected=corrected[-1]))
        print(json.dumps(choices[-1]), flush=True)
    report = dict(train_prompts=len(train), held_out_prompts=len(held), top_k=k,
                  train_tokens=sum(len(t['ids']) for t in train), held_out_tokens=sum(len(t['ids']) for t in held),
                  held_out_baseline_recall=sum(baseline) / layers, held_out_corrected_recall=sum(corrected) / layers,
                  choices=choices)
    print(json.dumps({key: report[key] for key in ('held_out_baseline_recall', 'held_out_corrected_recall')}))
    trace_hash = hashlib.sha256()
    for path in train_files:
        trace_hash.update(path.read_bytes())
    state['state_dict'] = dict(router_weight=weights, router_bias=biases)
    state['training'] = dict(trained=True, method='ridge logit-residual correction of the pre-attention MLP-mixer router',
                             initializer=state['training'], traces=args.trace, train_sha256=trace_hash.hexdigest(),
                             held_out={key: value for key, value in report.items() if key != 'choices'})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    output.with_suffix('.fit.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
