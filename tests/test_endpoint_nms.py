"""Endpoint NMS mode collapse against hand-derived oracles."""

import pytest
import torch

from womd.endpoint_nms import nms_predictions

# Two-point rows: the first point is ignored, the second is the endpoint.
THREE_NEAR_ONE_FAR = torch.tensor(
    [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.2, 0.0],
        [0.0, 0.0, 0.4, 0.0],
        [1.0, 1.0, 10.0, 0.0],
    ]
)


def test_two_clusters_mean_centres_and_shares() -> None:
    """Three nearby endpoints form one mode centred on their mean, not on the
    picked sample; the far endpoint is the other."""
    predictions = nms_predictions(THREE_NEAR_ONE_FAR, k=2, radius_m=1.0)
    torch.testing.assert_close(
        predictions.centres,
        torch.tensor([[0.0, 0.0, 0.2, 0.0], [1.0, 1.0, 10.0, 0.0]]),
    )
    torch.testing.assert_close(
        predictions.confidences, torch.tensor([0.75, 0.25])
    )


def test_leftover_slot_takes_half_weight() -> None:
    """An unfilled third slot repeats the first sample at weight 0.5."""
    predictions = nms_predictions(THREE_NEAR_ONE_FAR, k=3, radius_m=1.0)
    torch.testing.assert_close(
        predictions.centres,
        torch.tensor(
            [[0.0, 0.0, 0.2, 0.0], [1.0, 1.0, 10.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
        ),
    )
    torch.testing.assert_close(
        predictions.confidences, torch.tensor([3.0, 1.0, 0.5]) / 4.5
    )


def test_identical_samples_fill_with_duplicates() -> None:
    """Six identical samples form one mode; five unfilled slots repeat it."""
    samples = torch.tensor([1.0, 2.0, 3.0, 4.0]).repeat(6, 1)
    predictions = nms_predictions(samples, k=6, radius_m=1.0)
    torch.testing.assert_close(predictions.centres, samples)
    torch.testing.assert_close(
        predictions.confidences,
        torch.tensor([6.0, 0.5, 0.5, 0.5, 0.5, 0.5]) / 8.5,
    )


def test_radius_is_strict() -> None:
    """An endpoint exactly radius_m away is not a neighbour."""
    samples = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    predictions = nms_predictions(samples, k=1, radius_m=1.0)
    torch.testing.assert_close(predictions.centres, torch.tensor([[0.0, 0.0]]))
    torch.testing.assert_close(predictions.confidences, torch.tensor([1.0]))


@pytest.mark.parametrize(
    ("samples", "k", "radius_m", "message"),
    [
        (torch.zeros(4, 2, 2), 1, 1.0, "shape"),
        (torch.zeros(3, 3), 1, 1.0, "width"),
        (torch.zeros(2, 4), 3, 1.0, "need at least k=3"),
        (torch.zeros(3, 4), 0, 1.0, "k must be at least 1"),
        (torch.zeros(3, 4), 1, 0.0, "radius_m must be finite"),
    ],
)
def test_rejects_bad_inputs(samples, k, radius_m, message) -> None:
    """Each rule raises ValueError naming the offending value."""
    with pytest.raises(ValueError, match=message):
        nms_predictions(samples, k=k, radius_m=radius_m)


def test_order_and_sum() -> None:
    """Shares sum to 1 and are non-increasing; centres keep the row width."""
    generator = torch.Generator().manual_seed(0)
    samples = torch.randn(64, 160, generator=generator) * 3
    predictions = nms_predictions(samples, k=6)
    assert predictions.centres.shape == (6, 160)
    assert predictions.confidences.shape == (6,)
    torch.testing.assert_close(predictions.confidences.sum(), torch.tensor(1.0))
    confidences = predictions.confidences
    assert bool((confidences[:-1] >= confidences[1:]).all())
