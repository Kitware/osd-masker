# Examples

This directory hosts the OSDMasker examples.

## Implementation Guide

Example notebooks that download or generate data should place that data in the
`data` sub-directory.

Notebooks should also be included in the CI jobs so their execution is checked
automatically. Document any exceptions in the section below.

## Requirements

To run a notebook locally, install [Jupyter Notebook](https://jupyter.org/):

```bash
python -m pip install notebook
```

Run the notebook's setup cells before the rest of the example. These cells
install its Python dependencies, including PyTorch when needed.

## Download and Run Locally

On a notebook's documentation page, select **Jupyter notebook** at the top of
the page to save the `.ipynb` file. Open the downloaded file with Jupyter:

```bash
jupyter notebook path/to/notebook.ipynb
```

Read the notebook's setup and data instructions before running the example.

### Notebooks with Repository Helper Files

Some notebooks currently need helper files from this repository in addition to
the `.ipynb` file:

- [OSDMasker Tutorial](osd_masker_tutorial.ipynb) uses `data/model.pth`.

For these notebooks, download or clone the repository and keep its directory
structure intact. Open the notebook with Jupyter and run its setup cells as
above.

## Data

Some notebooks may require additional data. Most of this data will be downloaded
when running the notebook. However, some notebooks rely on
[Git LFS](https://git-lfs.com/) being installed for data access.

______________________________________________________________________

This README is adapted from
[MONAI Tutorials](https://github.com/Project-MONAI/tutorials)
