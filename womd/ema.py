"""An exponential moving average of a network's weights, which the diffusion
sampler uses in place of the raw weights.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

# The average's half-life is about 1,390 optimiser steps, about half an epoch
# at the 2,850 steps per epoch of the full training set.
EMA_DECAY = 0.9995


def make_ema(network: nn.Module, decay: float) -> AveragedModel:
    """An average of the network's weights and buffers that moves by 1 - decay
    of the gap to the current weights at each update. Its first update copies
    the weights.
    """
    if not 0.0 < decay < 1.0:
        raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
    return AveragedModel(
        network, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True
    )


@contextlib.contextmanager
def swapped_in(network: nn.Module, ema: AveragedModel) -> Iterator[None]:
    """Runs the block with the average's weights in the network, then puts the
    network's own weights back, even when the block raises.
    """
    kept = {key: value.clone() for key, value in network.state_dict().items()}
    network.load_state_dict(ema.module.state_dict())
    try:
        yield
    finally:
        network.load_state_dict(kept)
