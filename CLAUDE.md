# CLAUDE.md

Thesis fork of 3D Gaussian Splatting. Everything base-3DGS (`scene/`, `gaussian_renderer/`, `arguments/`, `submodules/`, `train.py`, etc.) is out of scope for now — near-identical to upstream, ignore it until told otherwise.

## Current focus

Single-image super-resolution ablation. The scope is the `cnn_models/` directory plus the root `cnn_test.py` harness. All the model files share the class name `GaussianImplicitUpscaler` with the same external signature (`forward(x_lr) -> dict` with an `"image"` key), so they are **drop-in swappable by changing one import line** in `cnn_test.py`.

Goal (from the ablation): show that a small model *specialized* by overfitting a single image (x4, ~4k iters) can beat a general pretrained SR network. The `claude` variant is the current best (PSNR ~34.5 vs v2 ~28.7).

The old `autoencoder/` directory (`cnn_model*.py`, `model.py`, `test*_upscale.py`, `check.py`, `compare_metrics.py`, `main.py`, `resize*.py`) is legacy/out of scope — ignore unless told otherwise. Its `test_images/` folder is still used as the test-image source.

### The shared architecture (v1 base)

All variants except `cnn_model_full.py` follow the same template, built entirely inside `forward()` from a single `x_lr` argument:

- **Side-channels** concatenated to the LR RGB: a Sobel-style edge map, a downsample-error map (`x_lr - down↓up`), and a 2-channel coordinate grid.
- `ResBlock`: two 3x3 convs + LeakyReLU(0.2), residual add, then another LeakyReLU.
- **Reconstruction is residual on a bicubic base**: PixelShuffle output is *added* to `bicubic(x_lr)`, and the final conv is zero-initialized so the net starts as a no-op (pure bicubic) and learns only the residual.
- Output dict: `{"image": clamp(bicubic + residual, 0, 1), "residual_map": abs(residual)}`.
- If PixelShuffle output size ≠ `final_size`, bilinear-interpolates to fit.

The ablation isolates three additive features on top of this base:

| File | Feature(s) added over v1 base |
|---|---|
| `cnn_model_v1.py` | **BASE** — 11-ch input (RGB+edges+err+grid), 2 standard ResBlocks, `Sequential` body |
| `cnn_model_v1_PE.py` | **+PE** — Fourier positional encoding of the coord grid (sin/cos at freqs `2^0..2^(L-1)·π`) alongside the raw grid |
| `cnn_model_v1_DIL.py` | **+DIL** — ResBlocks with dilations (1, 2) for a wider receptive field |
| `cnn_model_v1_GFF.py` | **+GFF** — Global Feature Fusion: outputs of all ResBlocks concatenated → 1x1 conv → added back to head feature (uses `ModuleList` + `head`/`tail`, not `Sequential`) |
| `cnn_model_PE_DIL_GFF.py` | **PE + DIL + GFF** all together |
| `cnn_model_v2.py` | Currently = **PE + DIL, no GFF** (`Sequential` body). This is the file `cnn_test.py` imports as `cnn_model`. |

Note: the v1-family default `upscale_factor=2`, but `cnn_test.py` passes `upscale_factor=scale=4`; the PixelShuffle-then-bilinear-fit path handles the mismatch.

### `cnn_model_claude.py` — current best

The "specialized single-image" heavy variant. Same external contract, richer body:

- Same side-channels + Fourier PE as above.
- **Residual Dense Blocks (RDN-style)**: dense growth convs + Local Feature Fusion (1x1) + **Channel Attention (RCAN CALayer)** + local residual. Blocks use cycling dilations (1,2,3).
- **Global Feature Fusion** across all RDBs.
- **Genuine x4 upscale**: `log2(upscale)` stages of `Conv → PixelShuffle(2) → LeakyReLU` (the net does the whole enlargement, not a masked interpolation), on a bicubic base as residual, tail zero-init → starts as no-op.
- Default `upscale_factor=4`.

### `cnn_model_full.py` — end-to-end, non-residual

The exception to the template. Takes raw 3-channel `x_lr` straight through — **no side-channels, no bicubic skip**:

- `feature_extractor`: `Conv2d(3→hidden)` → 2x `ResBlock` → `Conv2d(hidden → out·upscale²)` → `PixelShuffle`, then bilinear-fit to `final_size`.
- Kaiming init on all convs (no zero-init trick).
- Output dict has only `"image"` (not residual-based).

### `cnn_test.py`

Standalone harness to train/evaluate one upscaler on a single image, fully decoupled from Gaussians.

- Imports the model under test via `from cnn_models import cnn_model_v2 as cnn_model` (line 8) — **swap this line to switch variant**.
- `run_inference()`: loads one HR image, downsamples it (`scale=4`) to build the LR input, instantiates `cnn_model.GaussianImplicitUpscaler(hidden_dim=64, final_size=…, upscale_factor=scale)`, and **trains it** (the loop is now active) with Adam lr `1e-3`.
- Loss: `0.75·L1(pred, hr) + 0.25·get_spatial_high_freq_loss_pct(pred, hr, 20%)`. Also defined for reuse: `frequency_loss` (FFT magnitude L1), `sobel_loss` (Sobel edge MSE), `LossBalancer` (auto-balances MSE vs frequency weight).
- `get_spatial_high_freq_loss_pct`: circular high-pass mask in FFT space, inverse-transformed to pixel space, MSE on the high-freq residual — same idea as `train.py`'s spatial loss.
- `EDSR_upscale()` / `test_upscaler()` — vendored EDSR / `super_image` pretrained models as reference baselines; not on the active path.
- `compute_metrics()` / `evaluate()` — PSNR, SSIM (skimage), LPIPS (vgg).
- Saves a loss-curve plot, a training-evolution GIF, and the final image to the output dir.
- Entry point (`__main__`): `autoencoder/test_images/bici_1237.JPG`, `iterations=4000`, `scale=4`, output to `output_saved/`.

## Exploration log / next direction (2026-07-18)

**Thesis reframe (important — supersedes the "super-resolution" framing).** The goal is
NOT to increase resolution. It is **efficient low-res training**: train 3DGS on 4K
datasets at a *lower* render resolution (cheaper compute/memory) and recover a result as
close as possible to the native 4K, via the v2 CNN. The 4K GT is available and is only
used as supervision (the CNN *needs* the GT). So the honest question is not "what signal
adds resolution?" (none — the Gaussians are band-limited, all sub-LR detail is
hallucinated from GT) but **"what conditions the pipeline so the cheap LR is more
recoverable?"**. NOTE: the user uses **v2**, not the `claude` model (too heavy).

**Ruled out earlier:** multi-frame / sub-pixel shifting (band-limited renders → no new
info) and the gradient-aware CUDA upscaling paper (arXiv 2503.14171) — only ~+0.25 dB
over bicubic at 4x, not worth modifying the CUDA rasterizer. Its win is speed, not
quality. Dropped.

### LearnableDownsampler — RULED OUT (2026-07-19)

**Idea (single-image toy, was positive):** instead of a fixed low-pass (which *discards*
HF), let a net learn a downsampling that *encodes recoverable HF* into the LR — a "secret
code" a jointly-trained v2 learns to decode. On one image (bici_1237, x4) this gave
+0.36 dB with tiny, honest LR drift (~2/255). Files: `cnn_models/learnable_downsampler.py`
(`LearnableDownsampler`, zero-init no-op start), `cnn_test_2.py` (toy A/B harness).

**Outcome in the real 3DGS pipeline: no gain.** The `LearnableDownsampler` was wired into
`train.py` (at the `GT → downsample` step, so it shapes the Gaussian supervision target).
After further testing, **with vs without the downsampler makes no measurable difference** —
the earlier "+0.3 dB" did not hold up. Likely because the band-limited Gaussians sit
*between* downsampler and v2 and erase the encoded HF, and there's no practical gradient
path to co-train downsampler+v2 through them (the "secret code" the toy relied on can't
form). **Approach dropped.** The downsampler wiring in `train.py`, `learnable_downsampler.py`
and `cnn_test_2.py` are legacy artifacts of this experiment — ignore unless revisiting.

The open question from the reframe still stands: **what conditions the cheap LR render so
it's more recoverable by v2?** The downsampler was one answer that didn't pan out.

## Note

License (`LICENSE.md`, Inria/MPII) is non-commercial, research-only — flag before suggesting commercial reuse.
