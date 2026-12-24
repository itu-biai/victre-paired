# VICTRE-Paired

[![arXiv](https://img.shields.io/badge/arXiv-2612.39259-b31b1b.svg)](https://arxiv.org/abs/2612.39259)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-victre--paired-yellow)](https://huggingface.co/datasets/yusuf-talha/victre-paired)
[![DOI](https://img.shields.io/badge/DOI-10.57967%2Fhf%2F12225-blue)](https://doi.org/10.57967/hf/12225)

Code for **VICTRE-Paired**, a paired dataset for limited-angle digital breast tomosynthesis (DBT) reconstruction
built from the VICTRE in silico imaging trial.

> Y. T. Başak, M. O. Ünal, M. Ertaş, İ. Yıldırım. *VICTRE-Paired: a multi-dose breast tomosynthesis dataset for low-dose reconstruction, denoising and lesion detection.*
> arXiv:2612.39259 (2026). Data Descriptor submitted to Scientific Data.

[![VICTRE-Paired in two minutes](docs/victre_paired_overview.gif)](https://huggingface.co/datasets/yusuf-talha/victre-paired)

*VICTRE-Paired in two minutes. Click the preview to watch the video with sound on Hugging Face.*

- **Data:** [huggingface.co/datasets/yusuf-talha/victre-paired](https://huggingface.co/datasets/yusuf-talha/victre-paired) (CC BY 4.0), DOI [10.57967/hf/12225](https://doi.org/10.57967/hf/12225).
- **Source:** VICTRE trial on The Cancer Imaging Archive (CC BY 3.0) and lesion locations from
  [DIDSR/VICTRE](https://github.com/DIDSR/VICTRE).

## What each file holds

2,993 phantoms (train 2,349 / validation 322 / test 322) in four breast-density classes, one compressed NumPy
file per phantom. Each file holds the 25 Monte Carlo projections over ±25° and the mammogram at full dose; low-dose
projections and mammograms at 50, 25 and 10 % dose, made by adding calibrated quantum and electronic noise in the pre-log intensity domain; an OS-SART
reconstruction of the full-dose projections (`sart_full`, the primary reference); VICTRE's own reconstruction
(`victre_fbp`, second reference, for the 2,760 phantoms whose reconstruction TCIA provides); the breast mask, the
acquisition geometry, lesion locations and the control locations of the signal-absent phantoms. The Data Descriptor lists all 29 fields.
Both references are full-dose reconstructions of the same projections, not the phantom itself; the Usage Notes
of the Data Descriptor give the recommended evaluation protocol.

## Files

| file | purpose |
|---|---|
| `dataset_generate.py` | Downloads the VICTRE source data and writes one file per phantom (resumable). |
| `dataset_test.py` | Validates every file (keys, shapes, noise simulation) and computes baseline metrics against `sart_full` on the chosen splits; writes `validation.md` and `preview.png`. |
| `dbt_2026v1_manifest.csv` | Fixed splits of the 384 phantoms of the preliminary version; these phantoms keep their split. |
| `notebooks/` | Google Colab notebooks that generated the release and produced every figure, table and number of the Data Descriptor (below). |
| `notebooks/generators/` | The scripts that write the notebooks (`python3 build_01_analysis.py 01_analysis_colab.ipynb`); edit these, not the notebooks. |

### Notebooks

| notebook | GPU | what it does |
|---|---|---|
| `00_generation_colab.ipynb` | yes | Runs `dataset_generate.py` over the collection in resumable sessions, then `dataset_test.py`, then writes `manifest.csv`. |
| `01_analysis_colab.ipynb` | yes | Registry of the release, DELTA check of every file, and per-phantom baselines, detection, depth alignment, noise and forward-model residual on the test split. |
| `02_figures_tables_colab.ipynb` | no | Every figure, table and number of the Data Descriptor (`numbers.tex`), from the outputs of 01, 03–06. |
| `03_extra_analysis_colab.ipynb` | yes | Four classical methods × three doses × two projection sources (Monte Carlo and synthetic), noise spectra, forward-model residuals; SART pass count and SART-TV weight chosen on the validation split. |
| `04_training_colab.ipynb` | yes | A small supervised U-Net experiment showing that the training split is usable (supplementary material). |
| `05_diagnostics_colab.ipynb` | yes | Diagnostics of depth alignment, scale, noise ratio and zero voxels of the reference. |
| `06_delta_colab.ipynb` | yes | Checks the volume-height constant `DELTA` against VICTRE's own reconstruction. |
| `07_delta_patch_colab.ipynb` | yes | Recomputes `sart_full`, `breast_mask` and `volume_box_mm` of the dense, heterogeneous and scattered phantoms from the stored 16-bit full-dose projections after `DELTA` was finalised; the other arrays do not depend on `DELTA`. |

The notebooks read the scripts and the data from Google Drive; the paths are set in their first cells.

## Usage

Both scripts need a CUDA GPU and the ASTRA toolbox. The dependencies are declared in each script header, so
[uv](https://docs.astral.sh/uv/) can run them directly:

```bash
uv run dataset_generate.py --cache ./victre_cache --output ./victre_paired
uv run dataset_test.py --data ./victre_paired
```

`--limit 8` runs a smoke test on the first eight phantoms. Noise is drawn from generators seeded by the phantom
identifier, so a rerun from the same source data gives the same low-dose arrays. The configuration of every run is
written to `config.json` in the output folder.


## Citation

If you use the dataset or the code, please cite the Data Descriptor, the dataset itself and the VICTRE sources it is
derived from. The Data Descriptor is available on arXiv and has been submitted to Scientific Data. The journal
reference will be added on publication. GitHub's "Cite this repository" button gives the Data Descriptor.

```bibtex
@article{basak2026victrepaired_arxiv,
  author        = {Başak, Yusuf Talha and Ünal, Mehmet Ozan and Ertaş, Metin and Yıldırım, İsa},
  title         = {{VICTRE-Paired}: a multi-dose breast tomosynthesis dataset for low-dose reconstruction, denoising and lesion detection},
  journal       = {arXiv preprint arXiv:2612.39259},
  year          = {2026},
  eprint        = {2612.39259},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  url           = {https://arxiv.org/abs/2612.39259}
}

@misc{basak2026victrepaired,
  author    = {Başak, Yusuf Talha and Ünal, Mehmet Ozan and Ertaş, Metin and Yıldırım, İsa},
  title     = {{VICTRE-Paired}},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12225},
  url       = {https://huggingface.co/datasets/yusuf-talha/victre-paired}
}
```

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (see the Data Descriptor).
