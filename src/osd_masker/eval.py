"""Command line utility for running inference using an OSDMasker model."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Empty, Queue

import av
import av.container
import torch
from tqdm import tqdm

from osd_masker.data_io import (
    _ReadVideoThreadContext,
    allocate_tensor,
    postprocess_batch,
    preprocess_batch,
)
from osd_masker.model import OSDMasker


def image_has_burnin(*, tensor: torch.Tensor, args: argparse.Namespace) -> bool:
    """Return true if any pixel has greater than 95% confidence."""
    return bool(torch.any(tensor >= int(args.threshold * 255)).cpu().numpy().sum())


def validate_args(args: argparse.Namespace) -> None:  # noqa: C901 - no clean way to cut this
    """Throw ValueError if the given args don't make sense."""
    if not os.path.isfile(args.model):
        raise ValueError("Model path given is not an existing file")
    if args.image is not None:
        if args.output is not None and not str(args.output).lower().endswith(".png"):
            raise ValueError("Only .png image outputs supported")
        if not os.path.isfile(args.image):
            raise ValueError("Image given is not an existing file")

    if args.video is not None:
        if args.output is not None and not str(args.output).lower().endswith(".mp4"):
            raise ValueError("Only .mp4 video outputs supported")
        if not os.path.isfile(args.video):
            raise ValueError("Video given is not an existing file")

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1")
    if args.threshold < 0.0 or args.threshold > 1.0:
        raise ValueError("Threshold must be between 0.0 and 1.0")
    if args.output is None and not args.probe:
        raise ValueError("No --output or --probe given; nothing to do")


@torch.no_grad()
def load_model(args: argparse.Namespace) -> OSDMasker:
    """Load model for inference."""
    model = OSDMasker()
    state = torch.load(args.model, map_location=args.device, weights_only=True)
    model.load_state_dict(state)
    model.to(args.device).eval().half()
    if args.video is not None and not args.no_compile:
        model.forward = torch.compile(model.forward)
    return model


@torch.no_grad()
def run_image(*, model: OSDMasker, args: argparse.Namespace) -> int:
    """Produce a mask from an image."""
    # We can use av to load common image formats as if they were single-frame videos
    with av.open(args.image, mode="r") as container:
        if not isinstance(container, av.container.InputContainer):
            raise RuntimeError("Failed to create input container")
        raw_frame = next(container.decode(video=0))
    image = raw_frame.to_ndarray(format="gray")
    height, width = image.shape

    # Give data to torch
    tensor = allocate_tensor(height=height, width=width, device=args.device)
    tensor[0, 0, :height, :width] = torch.from_numpy(image)

    # Run model
    tensor = preprocess_batch(tensor, device=args.device)
    tensor = model(tensor)
    tensor = postprocess_batch(tensor)
    tensor = tensor[0, 0, :height, :width]

    if args.probe:
        # Return probe result
        return 0 if image_has_burnin(tensor=tensor, args=args) else 1

    if args.output is not None:
        # Write output mask as PNG file
        mask = tensor.cpu().numpy()
        raw_frame = av.VideoFrame.from_ndarray(mask, format="gray")
        with av.open(args.output, mode="w") as container:
            stream = container.add_stream("png")
            stream.width = width
            stream.height = height
            stream.format = raw_frame.format
            packets = stream.encode(raw_frame)
            container.mux(packets)

    return 0


@torch.no_grad()
def _process_video_thread(  # noqa: C901 - no clean way to cut this
    *,
    model: OSDMasker,
    args: argparse.Namespace,
    context: _ReadVideoThreadContext,
    queue_out: Queue,
) -> None:
    """Run the model on input frames and feed the output masks to a queue."""
    while True:
        batch = context.read_batch()

        if context.cancel.is_set():
            return

        if not batch.pts_list:
            # End of input
            break

        pts_list = batch.pts_list.copy()

        # Run batch
        tensor = preprocess_batch(batch.data, device=args.device)
        context.increment_read()
        tensor = model(tensor)
        tensor = postprocess_batch(tensor)
        masks = tensor[: len(pts_list), 0]

        context.cancel_loop(lambda masks=masks, pts_list=pts_list: queue_out.put((masks, pts_list), timeout=0.1))
        if context.cancel.is_set():
            return

    context.cancel_loop(lambda: queue_out.put((None, None), timeout=0.1))
    if context.cancel.is_set():
        return


@torch.no_grad()
def _write_video_thread(
    *,
    filename: str,
    queue_in: Queue,
    height: int,
    width: int,
    context: _ReadVideoThreadContext,
) -> None:
    """Write the output masks as frames to a new video file."""
    with av.open(filename, mode="w", format="mp4") as container_out:
        x265_params = {
            "log-level": "warning",
        }
        options = {
            "x265-params": ":".join(f"{key}={value}" for key, value in x265_params.items()),
        }
        stream_out = container_out.add_stream(
            "libx265",
            options=options,
            rate=context.container.streams.video[0].average_rate,
        )
        if not isinstance(stream_out, av.VideoStream):
            raise RuntimeError("Failed to create output video stream")
        stream_out.format = av.VideoFormat(name="gray", width=width, height=height)
        container_out.start_encoding()

        progress = tqdm(desc="writing", leave=False)
        stream_out = container_out.streams.video[0]
        while True:
            tensor_and_pts = context.cancel_loop(lambda: queue_in.get(timeout=0.1))
            if tensor_and_pts is None or tensor_and_pts[0] is None:
                container_out.mux(stream_out.encode(None))
                progress.close()
                return

            tensor, pts_list = tensor_and_pts

            masks = tensor[:, :height, :width].cpu().numpy()
            for i, mask in enumerate(masks):
                raw_frame = av.VideoFrame.from_ndarray(mask, format="gray")
                raw_frame.pts = int(pts_list[i] / stream_out.time_base)
                raw_frame.time_base = stream_out.time_base
                packets = stream_out.encode(raw_frame)
                container_out.mux(packets)
            progress.update(len(masks))


def run_video_threaded(*, model: OSDMasker, args: argparse.Namespace) -> None:
    """Run model on input video and write out each frame's mask to a video file."""
    with ThreadPoolExecutor(max_workers=3) as executor:
        context = _ReadVideoThreadContext(
            filepath=args.video,
            device=args.device,
            executor=executor,
            batch_size=args.batch_size,
        )
        try:
            height, width = context.shape
            process_out_queue = Queue(1)

            process_future = executor.submit(
                _process_video_thread,
                model=model,
                context=context,
                args=args,
                queue_out=process_out_queue,
            )

            write_future = executor.submit(
                _write_video_thread,
                filename=args.output,
                queue_in=process_out_queue,
                height=height,
                width=width,
                context=context,
            )

            for future in as_completed([context.future, process_future, write_future]):
                future.result()
        finally:
            context.cancel.set()


def probe_video_threaded(*, model: OSDMasker, args: argparse.Namespace) -> int:  # noqa: C901 - no clean way to cut this
    """Return 0 if the input video has burn-in, 1 otherwise."""
    with ThreadPoolExecutor(max_workers=2) as executor:
        context = _ReadVideoThreadContext(
            filepath=args.video,
            executor=executor,
            device=args.device,
            sample_interval_seconds=1.0,
        )
        try:
            process_out_queue = Queue(1)

            process_future = executor.submit(
                _process_video_thread,
                model=model,
                context=context,
                args=args,
                queue_out=process_out_queue,
            )

            progress = tqdm(desc="probing", leave=False)
            probe_result = 1
            while True:
                tensor_and_pts = None
                while True:
                    if context.cancel.is_set() or (process_future.done() and process_future.exception() is not None):
                        break
                    try:
                        tensor_and_pts = process_out_queue.get(timeout=0.1)
                        break
                    except Empty:
                        continue
                if tensor_and_pts is None or tensor_and_pts[0] is None:
                    break
                progress.update()
                if image_has_burnin(tensor=tensor_and_pts[0][0, : context.shape[0], : context.shape[1]], args=args):
                    probe_result = 0
                    context.cancel.set()
                    break

            progress.close()

            for future in as_completed([context.future, process_future]):
                future.result()
        finally:
            context.cancel.set()

    return probe_result


@torch.no_grad()
def main() -> None:  # pragma: no cover
    """Run the evaluation script."""
    parser = argparse.ArgumentParser("Detect burn-in in an image or video.")
    parser.add_argument("-m", "--model", type=Path, default=Path("data/model.pth"))
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("-i", "--image", type=Path)
    input_group.add_argument("-v", "--video", type=Path)
    parser.add_argument("-b", "--batch-size", type=int, default=1)
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("-o", "--output", type=Path)
    output_group.add_argument("-p", "--probe", action="store_true")
    parser.add_argument("-t", "--threshold", type=float, default=0.95)
    parser.add_argument(
        "-d",
        "--device",
        type=torch.device,
        default=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    )
    parser.add_argument("--no-compile", action="store_true")

    args = parser.parse_args()

    validate_args(args)

    model = load_model(args)

    if args.image is not None:
        exit(run_image(model=model, args=args))

    if args.video is not None:
        probe_result = probe_video_threaded(model=model, args=args) if args.probe else 0
        if probe_result == 0 and args.output is not None:
            run_video_threaded(model=model, args=args)
        exit(probe_result)


if __name__ == "__main__":
    main()
