# Hypersim irradiance dataset

```bash
bash scripts/hypersim_irradiance/download_and_preprocess_hypersim_irradiance.sh
```

This builder uses the albedo IID splits and downloads only `.color.hdf5` and
`.diffuse_illumination.hdf5` per scene. It needs no preprocessed depth or
albedo data. The default output and work directories are
`assets/datasets/marigold_train_irradiance` and
`assets/datasets/hypersim_irradiance_work`. For a custom output directory, set
`HYPERSIM_IRRADIANCE_DATASET_DIR` for both preprocessing and training. Set
`WORK_DIR` to change the staging location. Rerunning skips completed scenes.
Workers fetch only the frames in the split files using HTTP range requests.
Each worker downloads the next RGB/illumination pair while converting the
current one. The default is 16 processes. Set `WORKERS` to adjust concurrency.

Both passes use [Khronos PBR Neutral](https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md)
at unit exposure, with negative inputs clamped to zero. The RGB PNG uses the
sRGB transfer function and 8 bits per channel. The `irradiance_*.npy` target
stores the tone mapper's linear RGB output in [0, 1] as float16 with shape
`(768, 1024, 3)`. Non-finite pixels in either pass are masked via NaNs in the
target. The 29,080 targets alone take about 137 GB. The builder checks for
about 206 GB free for a fresh run, including an allowance for RGB PNGs.
Allow extra room for temporary HDF5 downloads. Reduce `WORKERS` to limit
staging space.
