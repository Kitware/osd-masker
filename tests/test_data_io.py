import os

import pytest
import torch

from osd_masker.data_io import allocate_tensor, load_training_videos_from_directory


@pytest.mark.parametrize(
    ("height", "width", "batch_size", "expected_shape"),
    [
        (7, 9, 2, (2, 1, 8, 16)),
        (16, 24, 1, (1, 1, 16, 24)),
    ],
)
def test_allocate_tensor(height: int, width: int, batch_size: int, expected_shape: tuple[int, int, int, int]) -> None:
    tensor = allocate_tensor(height=height, width=width, batch_size=batch_size, device=torch.device("cpu"))
    assert tensor.shape == expected_shape
    assert tensor.dtype == torch.uint8
    assert tensor.device == torch.device("cpu")


def test_load_training_videos_from_directory() -> None:
    path = os.path.join(os.path.dirname(__file__), "data")
    batch_size = 2
    device = torch.device("cpu")
    loader = load_training_videos_from_directory(path=path, batch_size=batch_size, device=device)
    for _, batch in zip(range(16), loader, strict=False):
        assert len(batch) == batch_size
        for data, mask, image_size in batch:
            for tensor in (data, mask):
                assert len(tensor.shape) == 4
                assert tensor.dtype == torch.float32
                assert tensor.device == device
                assert torch.amin(tensor).item() >= 0.0
                assert torch.amax(tensor).item() <= 1.0
                assert tensor.shape[:2] == (1, 1)
                assert tensor.shape[2] % 8 == 0
                assert tensor.shape[3] % 8 == 0
                assert tensor.shape[2] >= image_size[0]
                assert tensor.shape[2] - image_size[0] < 8
                assert tensor.shape[3] >= image_size[1]
                assert tensor.shape[3] - image_size[1] < 8

            assert data.shape[2:] == mask.shape[2:]
