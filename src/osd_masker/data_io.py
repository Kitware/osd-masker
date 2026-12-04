"""Utilities for image and video I/O."""

import math
import os
import random
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from queue import Empty, Full
from threading import Event
from typing import TypeVar

import av
import av.error
import torch


def allocate_tensor(*, height: int, width: int, device: torch.device, batch_size: int = 1) -> torch.Tensor:
    """Allocate a tensor to hold a batch of input images."""
    padded_height = (height + 7) // 8 * 8
    padded_width = (width + 7) // 8 * 8
    tensor = torch.empty(
        (batch_size, 1, padded_height, padded_width),
        dtype=torch.uint8,
        pin_memory=(device.type == "cuda"),
    )
    tensor[:, :, height:, :] = 0
    tensor[:, :, :height, width:] = 0
    return tensor


def preprocess_batch(tensor: torch.Tensor, *, device: torch.device) -> torch.Tensor:
    """Preprocess a batch of input images."""
    return tensor.to(device).half().div(255.0)


def postprocess_batch(tensor: torch.Tensor) -> torch.Tensor:
    """Postprocess a batch of output masks."""
    return tensor.sigmoid().mul(255).add(0.5).to(torch.uint8)


class _Batch:
    def __init__(self, data: torch.Tensor) -> None:
        self.data = data
        self.pts_list: list[Fraction] = []
        self.ready_for_more_data = Event()
        self.data_ready_for_use = Event()

        self.ready_for_more_data.set()


T = TypeVar("T")


class _ReadVideoThreadContext:
    def __init__(
        self,
        *,
        filepath: str,
        device: torch.device,
        executor: ThreadPoolExecutor,
        batch_size: int = 1,
        sample_interval_seconds: float = 0.0,
    ) -> None:
        self.sample_interval_seconds = sample_interval_seconds

        self.container = av.open(filepath, mode="r")

        try:
            height = self.container.streams.video[0].height
            width = self.container.streams.video[0].width
            self.shape = (height, width)

            self.batches = (
                _Batch(allocate_tensor(height=height, width=width, batch_size=batch_size, device=device)),
                _Batch(allocate_tensor(height=height, width=width, batch_size=batch_size, device=device)),
            )

            self.cancel = Event()

            self.future = executor.submit(_read_video_thread, context=self)
        except BaseException:
            self.container.close()
            raise

        self.read_index = 0

    def read_batch(self) -> _Batch:
        batch = self.batches[self.read_index]
        self.cancel_loop(lambda: batch.data_ready_for_use.wait(0.1))
        return batch

    def increment_read(self) -> None:
        batch = self.batches[self.read_index]
        batch.data_ready_for_use.clear()
        batch.ready_for_more_data.set()
        self.read_index = (self.read_index + 1) % 2

    def cancel_loop(self, fn: Callable[[], T]) -> T | None:
        while True:
            if self.cancel.is_set():
                return None
            try:
                result = fn()
                if result is False:
                    continue
                return result
            except (Empty, Full):
                continue


@torch.no_grad()
def load_training_videos_from_directory(  # noqa: C901 - no clean way to cut this
    *,
    path: str,
    batch_size: int,
    device: torch.device,
) -> Generator[list[tuple[torch.Tensor, torch.Tensor, tuple[int, int]]], None, None]:
    """Loads all .mp4 videos and corresponding mask videos from a directory."""
    files = sorted([file for file in os.listdir(path) if ".mask." not in file and file.endswith(".mp4")])
    if not len(files):
        raise RuntimeError(f"No .mp4 videos found in {path}")

    with ThreadPoolExecutor(max_workers=batch_size * 2) as executor:
        threads: list[list[_ReadVideoThreadContext]] = []
        new_threads: list[_ReadVideoThreadContext] = []
        try:

            def _set_up_batch(i: int) -> None:
                data_filepath = os.path.join(path, random.choice(files))  # noqa: S311 - not cryptographic
                mask_filepath = data_filepath.removesuffix(".mp4") + ".mask.mp4"

                new_threads.append(_ReadVideoThreadContext(filepath=data_filepath, device=device, executor=executor))
                new_threads.append(_ReadVideoThreadContext(filepath=mask_filepath, device=device, executor=executor))

                if new_threads[0].shape != new_threads[1].shape:
                    raise RuntimeError("Image and mask sizes do not match")

                if len(threads) == i:
                    threads.append(new_threads.copy())
                else:
                    for thread in threads[i]:
                        thread.cancel.set()
                        thread.future.result()
                    threads[i] = new_threads.copy()
                new_threads.clear()

            for i in range(batch_size):
                _set_up_batch(i)

            while True:
                batch: list[tuple[torch.Tensor, torch.Tensor, tuple[int, int]]] = []
                for i in range(batch_size):
                    while True:
                        data_thread, mask_thread = threads[i]

                        data_batch = data_thread.read_batch()
                        mask_batch = mask_thread.read_batch()

                        if data_thread.cancel.is_set() or mask_thread.cancel.is_set():
                            return

                        if len(data_batch.pts_list) != len(mask_batch.pts_list):
                            raise RuntimeError("Image and mask videos have different number of frames")

                        if not data_batch.pts_list or not mask_batch.pts_list:
                            _set_up_batch(i)
                            continue

                        batch.append(
                            (
                                data_batch.data.to(device).float().div(255.0),
                                mask_batch.data.to(device).float().div(255.0),
                                data_thread.shape,
                            ),
                        )

                        data_thread.increment_read()
                        mask_thread.increment_read()

                        break

                yield batch
        finally:
            for thread_pair in threads:
                for thread in thread_pair:
                    thread.cancel.set()
            for thread in new_threads:
                thread.cancel.set()


@torch.no_grad()
def _read_video_thread(  # noqa: C901 - no clean way to cut this
    *,
    context: _ReadVideoThreadContext,
) -> None:
    """Feed decoded video frames into a queue for another thread to read."""
    try:

        def _sample_frames() -> Generator[av.VideoFrame, None, None]:
            try:
                prev_sample_seconds = -math.inf
                for raw_frame in context.container.decode(video=0):
                    if raw_frame.pts is None or raw_frame.time_base is None:
                        raise RuntimeError("Video frame does not have timestamp information")
                    curr_sample_seconds = float(raw_frame.pts * raw_frame.time_base)
                    if curr_sample_seconds >= prev_sample_seconds + context.sample_interval_seconds:
                        prev_sample_seconds = curr_sample_seconds
                        yield raw_frame
            except av.error.EOFError:
                pass

        sampler = _sample_frames()
        while True:
            for batch in context.batches:
                context.cancel_loop(lambda batch=batch: batch.ready_for_more_data.wait(0.1))
                if context.cancel.is_set():
                    return

                batch.ready_for_more_data.clear()
                batch.pts_list.clear()

                count = 0
                for _, raw_frame in zip(range(batch.data.shape[0]), sampler, strict=False):
                    if raw_frame.pts is None or raw_frame.time_base is None:
                        raise RuntimeError("Video frame does not have timestamp information")
                    image = raw_frame.to_ndarray(format="gray")
                    batch.data[count, 0].numpy()[: image.shape[0], : image.shape[1]] = image
                    batch.pts_list.append(raw_frame.pts * raw_frame.time_base)
                    count += 1

                batch.data_ready_for_use.set()

                if count == 0:
                    return
    except BaseException:
        context.cancel.set()
        raise
    finally:
        context.container.close()
