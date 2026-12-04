"""Tests for loading the published SafeTensors checkpoint format."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from dmaw.algorithms.neural.inference import _load_checkpoint


def test_safetensors_checkpoint_splits_model_and_localizer_state(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "loc64.safetensors"
    save_file(
        {
            "model.embedder.weight": torch.tensor([[1.0, 2.0]]),
            "model.detector.bias": torch.tensor([3.0]),
            "localizer.head.1.weight": torch.tensor([[4.0, 5.0]]),
        },
        str(checkpoint_path),
    )

    checkpoint = _load_checkpoint(checkpoint_path)

    assert set(checkpoint) == {"model", "localizer"}
    assert torch.equal(
        checkpoint["model"]["embedder.weight"], torch.tensor([[1.0, 2.0]])
    )
    assert torch.equal(checkpoint["model"]["detector.bias"], torch.tensor([3.0]))
    assert torch.equal(
        checkpoint["localizer"]["head.1.weight"], torch.tensor([[4.0, 5.0]])
    )
