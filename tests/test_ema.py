"""Tests for the weight average the diffusion sampler reads, and for swapping
it into a network.
"""

import pytest
import torch
from torch import nn

from womd.ema import make_ema, swapped_in


def one_weight_network(value: float) -> nn.Linear:
    network = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        network.weight.fill_(value)
    return network


def test_average_of_two_updates() -> None:
    """The first update copies the weight 2.0; the second moves the average
    halfway to 4.0, so it reads 3.0.
    """
    network = one_weight_network(2.0)
    ema = make_ema(network, 0.5)
    ema.update_parameters(network)
    with torch.no_grad():
        network.weight.fill_(4.0)
    ema.update_parameters(network)
    torch.testing.assert_close(ema.module.weight, torch.full((1, 1), 3.0))
    assert int(ema.n_averaged) == 2


@pytest.mark.parametrize("decay", [0.0, 1.0, -0.1, 1.5])
def test_rejects_decay_outside_open_interval(decay: float) -> None:
    """Only a decay strictly between 0 and 1 makes an average."""
    with pytest.raises(ValueError, match=str(decay)):
        make_ema(one_weight_network(2.0), decay)


def test_swapped_in_restores_after_an_exception() -> None:
    """Inside the block the network holds the average's 3.0; after the
    exception it holds its own 2.0 again.
    """
    network = one_weight_network(2.0)
    ema = make_ema(network, 0.5)
    with torch.no_grad():
        ema.module.weight.fill_(3.0)
    with pytest.raises(RuntimeError, match="stop"), swapped_in(network, ema):
        torch.testing.assert_close(network.weight, torch.full((1, 1), 3.0))
        raise RuntimeError("stop")
    torch.testing.assert_close(network.weight, torch.full((1, 1), 2.0))
