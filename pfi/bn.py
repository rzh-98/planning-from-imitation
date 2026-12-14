"""Re-estimation of BatchNorm running statistics after fine-tuning."""
from __future__ import annotations

import torch


def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def precise_bn(model, batches, forward, n_batches=200):
    """Recompute the running statistics as the exact average over `n_batches` batches.

    batches: iterable yielding whatever `forward(model, batch)` consumes.
    Restores the train / eval mode and the BN momentum afterwards.  Returns the number of batches used."""
    layers = bn_layers(model)
    if not layers:
        return 0
    was_training = model.training
    moms = [m.momentum for m in layers]
    model.eval()
    for m in layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
        m.train()
    n = 0
    for batch in batches:
        if n >= n_batches:
            break
        forward(model, batch)
        n += 1
    for m, mom in zip(layers, moms):
        m.momentum = mom
    model.train(was_training)
    return n
