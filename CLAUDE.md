# CLAUDE.md

Thesis fork of 3D Gaussian Splatting. Everything base-3DGS (`scene/`, `gaussian_renderer/`, `arguments/`, `submodules/`, `train.py`, etc.) is out of scope for now — near-identical to upstream, ignore it until told otherwise.

## Current focus

Three files only:

- `autoencoder/cnn_model_3.py` — `GaussianImplicitUpscaler`
- `autoencoder/cnn_model_5.py` — `EndToEndCNNUpscaler`
- `cnn_test.py` — standalone test harness (root), imports `cnn_model_5` as `cnn_model`

Everything else in `autoencoder/` (`cnn_model.py`, `cnn_model_2.py`, `cnn_model_4.py`, `model.py`, `test_upscale.py`, `test2_upscale.py`, `test3_upscale.py`, `check.py`, `compare_metrics.py`, `main.py`, `resize*.py`) is old/unused for now — not in scope.

### `cnn_model_3.py` — `GaussianImplicitUpscaler`

Input: 11-channel tensor (low-res RGB + Sobel-style edge map + downsample-error map + 2-channel coordinate grid), built inside `forward()` from a single `x_lr` argument.

- `ResBlock`: two 3x3 convs + LeakyReLU(0.2), residual add, then another LeakyReLU.
- Body: `Conv2d(11→hidden_dim)` → 2x `ResBlock` → `Conv2d(hidden_dim → out_channels * upscale_factor²)`, then `nn.PixelShuffle(upscale_factor)`.
- Final conv/bias zero-initialized so the network starts as a no-op residual.
- Output is a dict: `{"image": bicubic_base + pixel_shuffle_residual (clamped [0,1])`, `"residual_map": abs(residual)}`.
- If PixelShuffle output size doesn't match `final_size`, bilinear-interpolates to fit.

### `cnn_model_5.py` — `EndToEndCNNUpscaler`

Simpler variant, no edge/error/grid side-channels — takes raw `x_lr` (3-channel) straight through.

- Same `ResBlock` definition as `cnn_model_3.py`.
- Body: `Conv2d(in_channels→hidden_dim)` → 2x `ResBlock` → `Conv2d(hidden_dim → out_channels * upscale_factor²)` → `PixelShuffle`.
- Kaiming init on all conv layers (no zero-init trick).
- Output dict has only `"image"` (no residual map, no bicubic skip connection — this one is not residual-based).

### `cnn_test.py`

Standalone harness to run/evaluate an upscaler outside the full 3DGS training loop, decoupled from Gaussians entirely.

- `run_inference()`: loads one HR image, downsamples it (`scale=8` by default in `__main__`) to build the LR input, instantiates a model, and evaluates.
- **Currently the training loop inside `run_inference` is commented out** — it just runs one bicubic upscale as `pred` and evaluates that, skipping the model entirely. Re-enable the commented block to actually train `cnn_model_5`'s `EndToEndCNNUpscaler` on this single image.
- Loss functions defined here (for use when re-enabling training): `frequency_loss` (FFT magnitude L1), `sobel_loss` (Sobel edge MSE), `get_spatial_high_freq_loss_pct` (circular high-pass mask in FFT space, inverse-transformed back to pixel space, MSE on the high-freq residual — same idea as `train.py`'s spatial loss). `LossBalancer` auto-balances MSE vs. frequency-loss weight via running averages.
- `EDSR_upscale()` — loads the vendored EDSR model as an alternative upscaler reference; not called in the active path (`run_inference` uses `upscale_bicubical` for the current no-op `pred`).
- `compute_metrics()` / `evaluate()` — PSNR, SSIM (skimage), LPIPS (vgg backbone).
- Entry point (`__main__`) runs on `autoencoder/test_images/bici_1237.JPG`, output to `output_saved/`.

## Note

License (`LICENSE.md`, Inria/MPII) is non-commercial, research-only — flag before suggesting commercial reuse.
