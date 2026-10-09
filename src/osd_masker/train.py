"""Command line utility for training an OSDMasker model."""

import argparse
from pathlib import Path

import torch

from osd_masker.data_io import load_training_videos_from_directory
from osd_masker.model import OSDMasker


@torch.no_grad()
def load_model(args: argparse.Namespace) -> OSDMasker:
    """Create and initialize model for training."""
    model = OSDMasker()
    if args.model is not None:
        # Load model from disk
        state = torch.load(args.model, map_location=args.device, weights_only=True)
        model.load_state_dict(state)
    model = model.to(args.device).train()
    if not args.no_compile:
        model.forward = torch.compile(model.forward)
    return model


@torch.no_grad()
def save_model(*, model: OSDMasker, args: argparse.Namespace) -> None:
    """Save model to file."""
    # Prevent user interruption during model saving to avoid writing only a partial file
    interrupted = False
    while True:
        try:
            torch.save(model.state_dict(), args.output)
            break
        except KeyboardInterrupt:
            interrupted = True

    if interrupted:
        raise KeyboardInterrupt


def train_model(args: argparse.Namespace) -> None:
    """Run a training loop."""
    model = load_model(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")

    for i, batch in zip(
        range(args.iterations),
        load_training_videos_from_directory(path=args.data_dir, batch_size=args.batch_size, device=args.device),
        strict=False,
    ):
        # Run batch
        losses = []
        pred_masks = []
        optimizer.zero_grad()
        for image, true_mask, image_size in batch:
            pred_mask = model(image)
            pred_masks.append(pred_mask)
            loss = loss_fn(  # noqa: FKA100 - no keywords available
                pred_mask[:, :, : image_size[0], : image_size[1]],
                true_mask[:, :, : image_size[0], : image_size[1]],
            )
            loss.backward()
            losses.append(loss.detach())
        total_loss = torch.stack(losses).mean()
        optimizer.step()

        if i % 10 == 0:
            print(f"{i:05}: {total_loss.detach().cpu().item():.5f}")

        if i % 100 == 0:
            save_model(model=model, args=args)

    save_model(model=model, args=args)


def main() -> None:  # pragma: no cover
    """Run the training script."""
    parser = argparse.ArgumentParser("Train a burn-in detection model.")
    parser.add_argument("-m", "--model", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("-b", "--batch-size", type=int, default=4)
    parser.add_argument("-n", "--iterations", type=int, default=10000)
    parser.add_argument(
        "-d",
        "--device",
        type=torch.device,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-compile", action="store_true")

    train_model(parser.parse_args())


if __name__ == "__main__":
    main()
