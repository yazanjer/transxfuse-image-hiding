# transxfuse-image-hiding

Code and results of the article *Imperceptibility versus recoverability in dual-branch CNN-transformer image hiding: a matched-budget, multi-seed comparison with invertible baselines*.

TransXFuse hides one to three images in a cover image. The repository also holds re-implementations of HiNet and of a DeepMIH-style method, trained with the same budget.

## Contents

| Path | Content |
|---|---|
| `src/transxfuse/` | models, JPEG channel, losses, metrics, training and evaluation |
| `configs/` | one YAML file per table row |
| `scripts/` | data preparation and qualitative inference |
| `analysis/` | seed statistics, paired tests, figures and an independent check of the reported numbers |
| `results/` | per-run histories, per-image test rows and summaries |
| `PREREGISTRATION.md` | study protocol and its amendments |

## Installation

```
pip install -e .[dev]
pytest -q
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- MS-COCO 2017 (https://cocodataset.org)
- DIV2K (https://data.vision.ee.ethz.ch/cvl/DIV2K/)

## Use

```
python scripts/prepare_data.py --out data
export DATA_DIR=data CKPT_DIR=ckpt OUT_DIR=out
python -m transxfuse.train    configs/e1_txf_n1.yaml seed=0
python -m transxfuse.evaluate configs/e1_txf_n1.yaml seed=0

# tables and paired tests from the released results
python analysis/build_bundle.py results
python analysis/verify.py
```

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.22965118. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
