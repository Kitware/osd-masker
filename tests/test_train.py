import argparse
import os
import pathlib

import pytest
import torch

from osd_masker.model import OSDMasker
from osd_masker.train import load_model, save_model, train_model


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_save_load_model(pytestconfig: pytest.Config, tmp_path: pathlib.Path, device: str) -> None:
    model_path_in = pytestconfig.rootpath / "data" / "model.pth"
    model_path_out = tmp_path / "model.pth"
    args = argparse.Namespace(model=model_path_in, device=device, output=model_path_out, no_compile=True)
    save_model(model=OSDMasker(), args=args)
    model = load_model(args)
    assert isinstance(model, OSDMasker)
    assert model.training


def test_train_model(tmp_path: pathlib.Path, device: str) -> None:
    model_path = tmp_path / "model.pth"
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    args = argparse.Namespace(
        model=None,
        device=device,
        output=model_path,
        batch_size=1,
        iterations=2,
        data_dir=data_dir,
        lr=1e-4,
        no_compile=True,
    )
    train_model(args)

    args.model = model_path
    model = load_model(args)
    assert isinstance(model, OSDMasker)
    assert model.training
