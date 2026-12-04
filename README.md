# OSD Masker

OSD Masker is a PyTorch model for estimating masks for text and other on-screen
display (OSD) elements burned into images or video frames.

## Installation

OSD Masker requires Python 3.10–3.14. To install via `pip`:

```bash
pip install osd-masker
```

For more detailed installation instructions, see the
[installation guide](docs/installation.rst).

## Basic Usage

The following example runs on a CPU and has been tested on Linux. A GPU is
optional but strongly recommended for using OSD Masker.

This example estimates a mask for a blank grayscale image:

```python
import torch

from osd_masker.model import OSDMasker

model = OSDMasker().eval()
image = torch.zeros(1, 1, 16, 16)

with torch.inference_mode():
    logits = model(image)
    mask = torch.sigmoid(logits) >= 0.5

print(mask.shape)  # torch.Size([1, 1, 16, 16])
```

The model takes grayscale tensors shaped `(N, 1, H, W)`, with pixel values
between 0 and 1 and height and width divisible by 8. The mask has the same
shape; `True` marks a predicted OSD pixel.

## Documentation

See the [installation guide](docs/installation.rst) and
[basic usage](docs/usage.rst) for more information.

To build the Sphinx-based documentation locally, run these commands from the
repository root:

```bash
# Install dependencies
poetry sync --with main,linting,tests,docs
# Navigate to the documentation root
cd docs
# Build the documentation
poetry run make html
# Open the generated documentation in your browser
firefox _build/html/index.html
```

## Acknowledgment

This material is based upon work supported by the Chief Digital and Artificial
Intelligence Office under Contract No. 519TC-23-9-2032. The views and
conclusions contained herein are those of the author(s) and should not be
interpreted as necessarily representing the official policies or endorsements,
either expressed or implied, of the U.S. Government.
