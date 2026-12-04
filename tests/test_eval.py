import argparse
import os
import pathlib

import pytest
import torch

from osd_masker.eval import load_model, probe_video_threaded, run_image, run_video_threaded
from osd_masker.model import OSDMasker


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_load_model(tmp_path: pathlib.Path, device: str) -> None:
    model_path = tmp_path / "model.pth"
    torch.save(OSDMasker().state_dict(), model_path)
    video_path = os.path.join(os.path.dirname(__file__), "data", "test.mp4")
    args = argparse.Namespace(model=model_path, device=device, video=video_path, no_compile=True)
    model = load_model(args)
    assert isinstance(model, OSDMasker)
    assert not model.training


def test_run_image(tmp_path: pathlib.Path, device: str) -> None:
    image_path = os.path.join(os.path.dirname(__file__), "data", "test.jpg")
    out_path = tmp_path / "out.png"
    args = argparse.Namespace(
        device=device,
        image=image_path,
        batch_size=1,
        output=out_path,
        probe=False,
        no_compile=True,
    )
    model = OSDMasker().eval().half().to(device)
    assert run_image(model=model, args=args) == 0
    assert os.path.isfile(out_path)
    assert os.stat(out_path).st_size > 0


def test_run_video(tmp_path: pathlib.Path, device: str) -> None:
    video_path = os.path.join(os.path.dirname(__file__), "data", "test.mp4")
    out_path = tmp_path / "out.mp4"
    args = argparse.Namespace(
        device=device,
        video=video_path,
        batch_size=1,
        output=out_path,
        probe=False,
        no_compile=True,
    )
    model = OSDMasker().eval().half().to(device)
    run_video_threaded(model=model, args=args)
    assert os.path.isfile(out_path)
    assert os.stat(out_path).st_size > 0


def test_probe_video(device: str) -> None:
    video_path = os.path.join(os.path.dirname(__file__), "data", "test.mp4")
    args = argparse.Namespace(
        device=device,
        video=video_path,
        batch_size=1,
        probe=True,
        no_compile=True,
        threshold=0.95,
    )
    model = OSDMasker().eval().half().to(device)
    assert probe_video_threaded(model=model, args=args) in (0, 1)
