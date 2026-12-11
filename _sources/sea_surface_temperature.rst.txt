Sea Surface Temperature
=======================

:Contributors: Mehdi Lakbar, Kishanthan Kingston, Kazem Ardaneh, Alban Planchat, Patricia Cadule, and Laurent Bopp

Overview
--------

This case study applies IPSL-AID to the statistical downscaling of Sea Surface
Temperature (SST) from a coarse resolution of 1° to a fine resolution of 1/20°
(0.05°), using the ESA SST product as the high-resolution target.

A **single model is trained on several regions at once** (multi-region
training) and can then be applied to any region at inference time
("train one model, apply everywhere"). Two regional domains are used:

- **Region 1, Western Indian Ocean** (Madagascar / Mozambique Channel /
  Agulhas): center (-17°, 50°), 840 × 1200 grid points.
- **Region 2, Caribbean Sea / eastern Caribbean**: center (12°, -64°),
  360 × 480 grid points.

Two models, both built on the NCSN++ backbone, are compared:

- a deterministic **U-Net** (``precond="unet"``), trained with a regression
  loss and applied in a single forward pass,
- a probabilistic **NCSN++ diffusion model** with variance-preserving
  preconditioning (``precond="vp"``), which generates the fine field by
  iterative sampling.

The main finding is that the U-Net gives the best deterministic scores (MAE,
RMSE, R²), while the diffusion model recovers fine-scale structures that the
U-Net systematically smooths out.

Data Preparation
----------------

**Target and inputs**

- Fine-resolution target: ESA SST at 1/20° (variable ``VAR_ST``).
- Coarse-resolution input: derived from the fine field by down/up-sampling to
  1° (``coarse_resolution_deg=1.0``).
- Conditioning inputs: coarse SST, latitude, longitude and the land-sea mask
  (``lsm``), i.e. 4 input channels. Time is encoded with ``cos_sin``
  normalization.
- The land-sea mask comes from a per-region constants file
  (``region_constants_files``).

**Treatment of land points**

SST is not defined over land, and conventional interpolation across the
coastline is problematic:

- the two fields live on different physical domains and the interpolation
  weights are misleading,
- land values are not irrelevant for the ocean values near the coast,
- boundary conditions at the coast are not interpolation-based (continuity of
  temperature and of heat flux), and
- artifacts introduced at the coast can propagate during coarsening.

To avoid this, the temperature on land points is replaced with the **ERA5 skin
temperature** (interpolated onto the ESA grid), which gives a continuous
"surface temperature" field (``VAR_ST``) over both ocean and land.

**Regional data and spatial blocks**

- Each region has its own data directory and constants file, passed through
  ``--region_datadirs`` and ``--region_constants_files``. The global
  coordinates are provided by ``--global_coordinates_file``.
- The domains are split into fixed spatial blocks of 120 × 240 grid points
  (41 blocks in total over the two regions).
- At each epoch, ``sbatch = 20`` blocks (about 50 %) are sampled at random and
  distributed across all regions to ensure spatial coverage ("sample fewer
  blocks and see the whole picture").

**Time periods**

- Training: 2000-2019 (``year_start`` / ``year_end``).
- Test / inference: 2020.

Model Configuration
-------------------

Both models share the same NCSN++ backbone (``arch="ncsnpp"``) and differ only
in the preconditioning and in how the conditioning is passed to the network.

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Parameter
     - U-Net
     - Diffusion
   * - Architecture
     - ``ncsnpp``
     - ``ncsnpp``
   * - Preconditioning
     - ``unet``
     - ``vp``
   * - Network input channels
     - 4 (coarse SST + lat + lon + LSM)
     - 1 (noisy target, ``in_channels``)
   * - Conditioning channels
     - none
     - 4 (``cond_channels``)
   * - Output channels
     - 1 (SST)
     - 1 (SST)
   * - Inference type
     - ``direct``
     - ``sampler``
   * - Parameters
     - 41,137,025
     - 41,139,329

Shared backbone settings:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Parameter
     - Value
   * - Model channels
     - 128
   * - Channel multipliers
     - [1, 2, 2, 2]
   * - Blocks per resolution
     - 2
   * - Attention resolutions
     - [30, 15]
   * - Dropout
     - 0.10
   * - Embedding / encoder / decoder
     - Fourier / residual / standard
   * - Resample filter
     - [1, 3, 3, 1]
   * - Noise channel multiplier
     - 2
   * - Precision
     - fp32

Training
--------

Both models are trained with the same data, blocks and hyper-parameters.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Parameter
     - Value
   * - Run type
     - ``train`` (multi-region, through ``--region_datadirs``)
   * - Epochs
     - 40
   * - Batch size
     - 32
   * - Learning rate
     - 1e-4
   * - Spatial blocks per epoch (``sbatch``)
     - 20 (about 50 % of the 41 blocks)
   * - Block size
     - 120 × 240
   * - Time normalization
     - ``cos_sin``
   * - Hardware
     - 1 NVIDIA GB200, 36 CPUs

The training and validation losses of both models decrease smoothly over the
40 epochs, with no sign of overfitting. The diffusion loss is noisier on the
validation set, as expected for a stochastic objective, and its values are not
comparable to the U-Net loss because the two objectives differ.

.. list-table:: Loss history over the 40 epochs.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_training_history_unet.png
          :alt: Training history, U-Net
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_training_history_diffusion.png
          :alt: Training history, diffusion
          :width: 100%


Inference
---------

Inference is run **regionally** on the test year (2020): the model predicts the
fixed blocks and the predictions are reconstructed into the full field of the
desired region. All fixed blocks are used during evaluation. An overlap ratio
of 0.02 between blocks is recommended at inference time to limit edge effects.
A whole region is processed in less than 30 minutes.

**U-Net**: ``inference_type="direct"``, a single deterministic forward pass.

**Diffusion model**: ``inference_type="sampler"``, with the following sampler
settings.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Parameter
     - Value
   * - Number of steps
     - 120
   * - ``sigma_min`` / ``sigma_max``
     - 0.002 / 80.0
   * - ``rho``
     - 7
   * - Solver
     - ``heun`` (``alpha = 1.0``)
   * - Stochasticity
     - ``s_churn = 40``, ``s_min = 0``, ``s_max = inf``, ``s_noise = 1.0``
   * - Discretization / schedule / scaling
     - ``vp`` / ``vp`` / ``vp``
   * - ``epsilon_s``
     - 1e-3
   * - CRPS
     - disabled (``compute_crps=false``)


Results
-------

**West Indian Ocean (Madagascar / Mozambique Channel / Agulhas)**

The U-Net reduces the error of the coarse field by roughly a factor of two
(MAE 0.245 K against 0.529 K for the coarse field; R² of 0.995 against 0.971).
The power spectral density of the prediction follows the truth up to the
smallest scales, whereas the coarse field loses energy at high wavenumbers. The
PDF and the upper quantiles (90 % to 99.5 %) are also well reproduced, and the
relative error stays below about 1 %.

**Caribbean Sea / eastern Caribbean**

The gain over the coarse field is even larger (MAE 0.158 K against 0.522 K; R²
of 0.993 against 0.873). The coarse field strongly underestimates the cold tail
of the PDF and the upper quantiles, which the prediction corrects.

**U-Net versus diffusion**

- In terms of deterministic metrics, the **U-Net always performs better** in
  both regions (see the Evaluation section).
- The U-Net always **misses some fine structures** (eddies, filaments, small
  gradients near islands and coasts), which appear smoothed in its predictions.
- The **diffusion model recovers these fine structures**, in both regions, at
  the price of slightly higher pointwise errors, which is typical of
  generative models. Its PSD, PDF and quantiles remain close to the truth.

Evaluation
----------


Models are evaluated on the 2020 test year, against the fine-resolution truth,
and compared with the coarse input.

**Metrics**

MAE, NMAE, RMSE, R², Pearson correlation and the KL divergence between the
predicted and true distributions.

**Diagnostics**

- Maps of the coarse field, the truth, the prediction and the difference
  *Pred - Truth*.
- Density scatter plots (model against truth, coarse against truth).
- Power spectral density as a function of the wavenumber (cycles/°).
- PDF of the surface temperature.
- Quantile-quantile plot (90 %, 95 %, 97.5 %, 99 %, 99.5 %).
- Maps of the relative error.

**Validation metrics, U-Net against diffusion**

.. list-table::
   :header-rows: 1
   :widths: 24 12 12 12 12 14 14

   * - Region / model
     - MAE (K)
     - NMAE
     - RMSE (K)
     - R²
     - Pearson
     - KL
   * - West Indian Ocean, U-Net
     - 0.241
     - 0.001
     - 0.400
     - 0.995
     - 0.997
     - 0.004
   * - West Indian Ocean, diffusion
     - 0.331
     - 0.001
     - 0.548
     - 0.990
     - 0.995
     - 0.002
   * - Caribbean, U-Net
     - 0.153
     - 0.001
     - 0.240
     - 0.993
     - 0.996
     - 0.003
   * - Caribbean, diffusion
     - 0.216
     - 0.001
     - 0.341
     - 0.986
     - 0.993
     - 0.002

**West Indian Ocean**

 .. list-table:: West Indian Ocean: coarse input, truth, prediction and difference (Pred - Truth).
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_unet_maps.png
          :alt: West Indian Ocean, U-Net, maps
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_diffusion_maps.png
          :alt: West Indian Ocean, diffusion, maps
          :width: 100%

.. list-table:: West Indian Ocean: density scatter plots, model against truth and coarse against truth.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_unet_scatter.png
          :alt: West Indian Ocean, U-Net, scatter
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_diffusion_scatter.png
          :alt: West Indian Ocean, diffusion, scatter
          :width: 100%

.. list-table:: West Indian Ocean: power spectral density of the prediction, the truth and the coarse field.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_unet_psd.png
          :alt: West Indian Ocean, U-Net, psd
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_diffusion_psd.png
          :alt: West Indian Ocean, diffusion, psd
          :width: 100%


.. list-table:: West Indian Ocean: PDF of the surface temperature.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_unet_pdf.png
          :alt: West Indian Ocean, U-Net, pdf
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_diffusion_pdf.png
          :alt: West Indian Ocean, diffusion, pdf
          :width: 100%

.. list-table:: West Indian Ocean: quantile-quantile plot of the surface temperature.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_unet_quantiles.png
          :alt: West Indian Ocean, U-Net, quantiles
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_diffusion_quantiles.png
          :alt: West Indian Ocean, diffusion, quantiles
          :width: 100%


**Caribbean Sea**

.. list-table:: Caribbean Sea: coarse input, truth, prediction and difference (Pred - Truth).
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_unet_maps.png
          :alt: Caribbean Sea, U-Net, maps
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_diffusion_maps.png
          :alt: Caribbean Sea, diffusion, maps
          :width: 100%

.. list-table:: Caribbean Sea: density scatter plots, model against truth and coarse against truth.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_unet_scatter.png
          :alt: Caribbean Sea, U-Net, scatter
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_diffusion_scatter.png
          :alt: Caribbean Sea, diffusion, scatter
          :width: 100%

.. list-table:: Caribbean Sea: power spectral density of the prediction, the truth and the coarse field.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_unet_psd.png
          :alt: Caribbean Sea, U-Net, psd
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_diffusion_psd.png
          :alt: Caribbean Sea, diffusion, psd
          :width: 100%

.. list-table:: Caribbean Sea: PDF of the surface temperature.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_unet_pdf.png
          :alt: Caribbean Sea, U-Net, pdf
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_diffusion_pdf.png
          :alt: Caribbean Sea, diffusion, pdf
          :width: 100%

.. list-table:: Caribbean Sea: quantile-quantile plot of the surface temperature.
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_unet_quantiles.png
          :alt: Caribbean Sea, U-Net, quantiles
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_diffusion_quantiles.png
          :alt: Caribbean Sea, diffusion, quantiles
          :width: 100%

Why a diffusion model?
~~~~~~~~~~~~~~~~~~~~~~

The metrics above show that both models work well, and that the U-Net is even
slightly better on every pointwise score (MAE, RMSE, R²). It is therefore
legitimate to ask why a diffusion model, which is more expensive to train and
to run, is needed at all.

The answer lies in what these scores measure. Downscaling is an ill-posed
problem: many different fine-scale fields (eddies, filaments, fronts, coastal
gradients) are compatible with the same 1° input. A deterministic network
trained with a pointwise loss learns the *conditional mean* of the fine field
given the coarse input, because this is what minimizes the expected error.
This mean is smooth by construction, since the small-scale details that cannot
be predicted exactly average out. Pointwise metrics reward exactly this
behavior, and they are dominated by the large scales and by the strong
land-sea contrasts, so they hardly reflect whether small-scale variability is
present in the prediction.

A diffusion model is trained differently: it learns the *conditional
distribution* of the fine field and generates one plausible realization by
sampling. The generated field has the right level of small-scale variability,
but the fine structures are not located exactly where they are in the truth.
This costs some pointwise accuracy (the "double penalty" effect: a sharp
structure slightly misplaced is penalized more than a smooth field), which
explains the higher MAE and RMSE of the diffusion model. It does not mean that
the prediction is worse. The two models answer different questions: the U-Net
gives the best estimate, the diffusion model gives a realistic field.

To see this, we look at two individual blocks, where the difference is not
hidden by the large-scale structure of the whole domain.

**Block 22, West Indian Ocean**

.. list-table:: West Indian Ocean, block 22: coarse input, truth, prediction and difference (Pred - Truth).
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_block22_unet.png
          :alt: West Indian Ocean, block 22, U-Net
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_wio_block22_diffusion.png
          :alt: West Indian Ocean, block 22, diffusion
          :width: 100%

**Block 3, Caribbean Sea**

.. list-table:: Caribbean Sea, block 3: coarse input, truth, prediction and difference (Pred - Truth).
   :widths: 50 50
   :header-rows: 1

   * - U-Net
     - Diffusion
   * - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_block3_unet.png
          :alt: Caribbean Sea, block 3, U-Net
          :width: 100%
     - .. figure:: ../../images/ipsl_aid_results/SST/sst_caribbean_block3_diffusion.png
          :alt: Caribbean Sea, block 3, diffusion
          :width: 100%

In both regions, the truth shows some complex small-scale temperature gradients.
The U-Net reproduces the large-scale pattern correctly, but the small-scale gradients
are a smooth, blurred version of the truth. The diffusion model recovers them in the same area.

**Conclusion**

- The U-Net is the better choice when the goal is the lowest pointwise error,
  for example a best estimate of the mean SST field.
- The diffusion model is the better choice when the small-scale variability
  matters, for example for gradients, fronts, extremes, or for applications
  such as coral reef thermal stress, where local anomalies are what counts.
- Because the diffusion model is stochastic, several samples can be generated
  for the same input, which gives a measure of the uncertainty of the
  downscaling (see CRPS, currently disabled with ``compute_crps=false``).
- To quantify the difference, a spectrum computed per block, or restricted to
  ocean pixels, would show the energy missing at small scales in the U-Net,
  which the full-domain PSD above does not resolve.
