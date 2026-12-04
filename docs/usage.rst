Basic Usage
===========

OSD Masker takes grayscale images as PyTorch tensors with shape ``(N, 1, H, W)``,
where ``N`` is the number of images. Pixel values must be floats between 0 and 1,
and height and width must be divisible by 8.

The example below runs the model on a blank 16 × 16 image.

.. code-block:: python

   import torch

   from osd_masker.model import OSDMasker

   model = OSDMasker().eval()
   image = torch.zeros(1, 1, 16, 16)

   with torch.inference_mode():
       logits = model(image)
       mask = torch.sigmoid(logits) >= 0.5

   print(mask.shape)  # torch.Size([1, 1, 16, 16])

The model returns a logit for each pixel. Applying ``torch.sigmoid`` converts
these to probabilities; the example uses a threshold of 0.5 to produce a boolean
mask. A ``True`` value marks a predicted OSD pixel.

Use ``model.load_state_dict(...)`` to load trained weights before running the
model. ``model.eval()`` disables dropout, and ``torch.inference_mode()`` disables
gradient tracking during inference.
