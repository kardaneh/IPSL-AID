# IPSL-AID

<p align="center">
  <img src="./images/AID.png" alt="IPSL-AID" width="30%">
</p>

[![CI Status](https://github.com/kardaneh/IPSL-AID/workflows/CI/badge.svg)](https://github.com/kardaneh/IPSL-AID/actions)
[![arXiv](https://img.shields.io/badge/arXiv-2604.03275-b31b1b.svg)](https://arxiv.org/abs/2604.03275)
[![License](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](LICENSE)
[![Documentation Status](https://github.com/kardaneh/IPSL-AID/workflows/Documentation/badge.svg)](https://ipsl-aid.readthedocs.io/en/latest/)

**IPSL-AID** is a high-performance research framework for **climate data downscaling** based on **diffusion models**, designed for **GPU clusters and HPC systems**. It turns coarse-resolution climate fields, such as global model outputs, into high-resolution fields that reproduce the fine-scale spatial variability seen in reference datasets like ERA5. The framework is built for large-scale distributed training and inference, so it can handle global and regional domains and long time series. It also supports a two-step workflow for climate model projections (e.g., CMIP7). First, **AID-BC** corrects the systematic biases of the coarse model toward a reference dataset, using quantile mapping or optimal transport. Then **IPSL-AID** generatively reconstructs the fine-scale structure block by block and assembles the blocks into a full global field at the reference resolution. The result is bias-corrected, high-resolution climate information, including near-surface temperature, wind components, precipitation, and etc.

<p align="center">
  <img src="./images/bc-aid.png" alt="Two-step framework: AID-BC bias correction followed by IPSL-AID generative downscaling" width="100%">
</p>

## Authors

- **Kazem Ardaneh**
- **Kishanthan Kingston**
- **Pierre Chapel**
- **Rosie Eade**

Developed at **CNRS** (2025)

## Documentation

Full documentation is available at: https://ipsl-aid.readthedocs.io/en/latest/

### License

This software is licensed under the
**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License**.

You are free to:

- **Share** — copy and redistribute the material in any medium or format
- **Adapt** — remix, transform, and build upon the material

Under the following terms:

- **Attribution** — You must give appropriate credit, provide a link to the license,
  and indicate if changes were made.
- **NonCommercial** — You may not use the material for commercial purposes.
- **ShareAlike** — If you remix, transform, or build upon the material, you must
  distribute your contributions under the same license as the original.

Full license text is available in the `LICENSE` file or at:
http://creativecommons.org/licenses/by-nc-sa/4.0/

For commercial licensing inquiries, please contact the authors.

### Funding

This work was supported by the project **S24JROI011** from the Grantham Foundation.

### Citation

If you use **IPSL-AID** in your research, please cite:

BibTeX:

```bibtex
@article{Kingston_et_al_2026,
    title={IPSL-AID: generative diffusion models for climate downscaling from global to regional scales},
    volume={5},
    DOI={10.1017/eds.2026.10066},
    journal={Environmental Data Science},
    author={Kingston, Kishanthan and Boucher, Olivier and Bouchet, Freddy and Chapel, Pierre and Eade, Rosemary and Lamarque, Jean-Francois and Lguensat, Redouane and Ardaneh, Kazem},
    year={2026},
    pages={e37}
}
```
