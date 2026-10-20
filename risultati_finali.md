# Risultati esperimenti

Scena: **bicycle** (salvo diversa indicazione). Valori verificati dai log dei run.

---

## 1. Input pulito vs render 3DGS — bicycle, images_4, x2

**Esperimento:** `isolate_upscaler.py` — la rete riceve `downscale(GT)` (LR pulito) invece del render delle gaussiane.
**Comando:** `python3 isolate_upscaler.py -m /tmp/iso_liif -s .../bicycle --images images_4 --eval [--model ve]`

| Modello | iter | TEST PSNR | TEST SSIM |
|---|---|---|---|
| LIIF plain | 7000 | 29.017 | 0.8616 |
| LIIF plain | 10000 | 29.205 | 0.8650 |
| LIIF + VE | 7000 | 28.638 | 0.8551 |
| LIIF + VE | 10000 | 28.932 | 0.8594 |

---

## 2. Confronto in pipeline (input = render 3DGS) — images_4, x2, TEST

**Esperimento:** pipeline completa 3DGS + upscaler, input LR = render delle gaussiane.

| Sorgente input LR | TEST PSNR | SSIM | LPIPS | NG | Time |
|---|---|---|---|---|---|
| LIIF input PULITO (isolate) | 29.21 | 0.865 | — | — | 10k it |
| 3DGS vanilla nativo x1 | 25.2874 | 0.7672 | 0.2374 | 4,946,389 | 46:55 |
| CNN x2 pipeline (no custom densify) | 24.4904 | 0.6978 | 0.3014 | 3,344,971 | 39:55 |
| LIIF x2 pipeline (no custom densify) | 24.4012 | 0.6939 | 0.3009 | 3,381,096 | 45:49 |
| Bicubica x2 pipeline | 23.9766 | 0.6593 | 0.3291 | 3,401,323 | 28:17 |

---

## 3. Comportamento VE e PE — images_8, x2, 7k iter

**Esperimento:** LIIF (`liif_model`). Config "small" = `hidden_dim=64, mlp_depth=1, mlp_hidden=64`; config "big" = `hidden_dim=128, mlp_depth=4, mlp_hidden=128`. Riferimento nativo = 3DGS a images_8 (x1).

### TEST
| Config | PSNR | SSIM | LPIPS | NG | Time |
|---|---|---|---|---|---|
| 3DGS classico images_8 (riferimento x1) | 25.7331 | 0.8021 | 0.2171 | 3,034,036 | 04:01 |
| LIIF small, senza VE | 23.6493 | 0.6280 | 0.3513 | 1,817,524 | 04:09 |
| LIIF small, con VE | 23.6169 | 0.6218 | 0.3585 | 1,813,417 | 04:40 |
| LIIF big, senza VE | 23.7282 | 0.6309 | 0.3497 | 1,827,530 | 06:09 |
| LIIF big, con VE | 23.5698 | 0.6167 | 0.3603 | 1,799,882 | 07:23 |
| Bicubica | 23.5675 | 0.6153 | 0.3673 | 1,828,514 | 02:51 |

### TRAIN
| Config | PSNR | SSIM | LPIPS |
|---|---|---|---|
| 3DGS classico images_8 | 24.8306 | 0.8416 | 0.2042 |
| LIIF small, senza VE | 22.8794 | 0.6890 | 0.3324 |
| LIIF small, con VE | 22.8720 | 0.6828 | 0.3414 |
| LIIF big, senza VE | 23.1020 | 0.6947 | 0.3282 |
| LIIF big, con VE | 22.9534 | 0.6763 | 0.3433 |
| Bicubica | 22.8997 | 0.6790 | 0.3465 |

---

## 4. Overfit singola immagine — espressività dei modelli

**Esperimento:** `test/test1_single_clean/` — `single_image.png` (1235×820), x2, 5000 iter, overfit puro (train=eval), input LR = `downscale(GT)` pulito, hidden_dim=64, seed=0, Adam 1e-4.

| Modello | PSNR | SSIM | LPIPS | Params (M) | Time (s) |
|---|---|---|---|---|---|
| bicubica (baseline) | 33.770 | 0.9343 | 0.1221 | 0.00 | 0.0 |
| cnn_model_PE_DIL_GFF | 40.357 | 0.9740 | 0.0656 | 0.18 | 127.9 |
| cnn_model_v1_PE | 40.310 | 0.9743 | 0.0664 | 0.17 | 112.8 |
| LIIF_model_v1_LTE | 40.170 | 0.9723 | 0.0678 | 0.28 | 545.4 |
| cnn_model_v1_GFF | 40.011 | 0.9722 | 0.0684 | 0.17 | 121.2 |
| cnn_model_v2 (PE+DIL) | 39.924 | 0.9729 | 0.0684 | 0.17 | 112.8 |
| cnn_model_v1 (base) | 39.745 | 0.9717 | 0.0701 | 0.16 | 106.5 |
| cnn_model_v3 | 39.719 | 0.9716 | 0.0704 | 0.18 | 111.4 |
| cnn_model_v3_VE | 39.713 | 0.9717 | 0.0709 | 0.16 | 106.9 |
| cnn_model_v1_DIL | 39.591 | 0.9712 | 0.0717 | 0.16 | 106.3 |
| LIIF_model_v2_VE | 38.470 | 0.9675 | 0.0757 | 0.22 | 210.8 |
| LIIF_model_v2 | 38.277 | 0.9669 | 0.0766 | 0.20 | 199.9 |
| LIIF_model_v1 | 38.240 | 0.9670 | 0.0759 | 0.23 | 397.0 |
| LIIF_model_v1_LE | 38.023 | 0.9667 | 0.0793 | 0.20 | 596.7 |
| mlp_model_v1 | 33.890 | 0.9330 | 0.1221 | 0.01 | 33.7 |

---

## 5. Generalizzazione tra viste — tutti i modelli

**Esperimento:** `test/test2_multi_clean/` — bicycle `images_4`, x2, 10000 iter, train su 169 viste / eval su 25 viste TEST held-out, input LR = `downscale(GT)` pulito, hidden_dim=64, seed=0. gap = PSNR(train)−PSNR(test).

| Modello | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | gap | Params (M) | Time (s) |
|---|---|---|---|---|---|---|---|
| bicubica (baseline) | 27.014 | 0.7890 | 0.2383 | 26.691 | −0.324 | 0.00 | 0 |
| LIIF_model_v1_LTE | 29.569 | 0.8717 | 0.1759 | 29.804 | 0.235 | 0.28 | 1106 |
| cnn_model_v1 (base) | 29.438 | 0.8692 | 0.1759 | 29.666 | 0.228 | 0.16 | 215 |
| cnn_model_v1_GFF | 29.413 | 0.8683 | 0.1762 | 29.620 | 0.207 | 0.17 | 245 |
| cnn_model_v1_DIL | 29.413 | 0.8684 | 0.1773 | 29.618 | 0.205 | 0.16 | 215 |
| cnn_model_v3_VE | 29.390 | 0.8680 | 0.1779 | 29.603 | 0.213 | 0.16 | 216 |
| cnn_model_v1_PE | 29.382 | 0.8681 | 0.1784 | 29.599 | 0.218 | 0.17 | 228 |
| cnn_model_v2 | 29.378 | 0.8677 | 0.1795 | 29.573 | 0.195 | 0.17 | 228 |
| cnn_model_PE_DIL_GFF | 29.364 | 0.8671 | 0.1799 | 29.593 | 0.229 | 0.18 | 258 |
| cnn_model_v3 | 29.353 | 0.8676 | 0.1797 | 29.582 | 0.229 | 0.18 | 225 |
| LIIF_model_v1_LE | 29.269 | 0.8658 | 0.1817 | 29.417 | 0.147 | 0.20 | 1246 |
| LIIF_model_v1 | 29.257 | 0.8653 | 0.1833 | 29.437 | 0.180 | 0.23 | 813 |
| LIIF_model_v2 | 29.207 | 0.8650 | 0.1813 | 29.387 | 0.180 | 0.20 | 409 |
| LIIF_model_v2_VE | 28.933 | 0.8594 | 0.1895 | 29.034 | 0.101 | 0.22 | 435 |
| mlp_model_v1 | 27.025 | 0.7953 | 0.2497 | 26.672 | −0.353 | 0.01 | 69 |

---

## 6. Single-image 3DGS (ImageGS) — punto di partenza

**Esperimento:** `test/imagegs_render/` — `single_image.png` (820×1235) fittata con `train.py --single_image --scale_factor 2` (camera sintetica, 7k iter). Render 3DGS a LR 410×617.

| Misura | PSNR | SSIM | LPIPS |
|---|---|---|---|
| ImageGS fit @LR (render vs downscale GT) | 45.598 | 0.9968 | 0.0090 |
| Baseline DA BATTERE (bicubica render LR → full vs GT) | 33.500 | 0.9300 | 0.1327 |
| Bicubica del LR pulito → full | 33.770 | 0.9343 | 0.1221 |
| full-res fit x1 (7k) | 40.914 | — | — |

---

## 7. Render single-image — DECOUPLED vs JOINT — x2, 5000 iter

**Esperimento:** input = render 3DGS (ImageGS) invece del pulito.
**Decoupled** (`test/render_single_decoupled/`): modello allenato sul pulito, poi applicato al render.
**Joint** (`test/render_single_joint/`): modello co-allenato col 3DGS, riceve render+depth+camera reali.

| Modello | Decoupled RENDER PSNR | Joint PSNR | Δ (joint−dec) |
|---|---|---|---|
| cnn_model_v3 | 38.370 (SSIM .9654 / LPIPS .0875) | 36.281 (.9508 / .1152) | −2.09 |
| LIIF_model_v2 | 37.308 (.9610 / .0915) | 34.556 (.9391 / .1308) | −2.75 |
| LIIF_model_v2_VE | 37.442 (.9615 / .0918) | 34.276 (.9338 / .1354) | −3.17 |
| bicubica(render) | 33.500 | 33.500 | — |

---

## 8. Render MULTI-vista — DECOUPLED — x2, 30000 iter

**Esperimento:** `test/render_multi_decoupled/` — bicycle `images_4`, x2, `--eval` (llffhold=8: train 169 / test 25 viste), 30000 iter. Stessa split per 3DGS e upscaler. Upscaler allenato sul pulito e applicato al render 3DGS multi-vista.
**Comando:** `python3 train.py -m test/render_multi_decoupled/<arch> -s .../bicycle --images images_4 --eval --use_cnn_model --cnn_arch <arch> --scale_factor 2 --disable_viewer --iterations 30000 --test_iterations 30000`

| Modello | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | NG | Time |
|---|---|---|---|---|---|---|
| LIIF_model_v2_VE (solo VE, `--disable_pe`) | 24.4333 | 0.6950 | 0.2971 | 24.9271 | 3,383,221 | 47:14 |
| cnn_model_v3 | 24.4296 | 0.6960 | 0.2965 | 24.9670 | 3,367,834 | 40:38 |
| LIIF_model_v2 | 24.3763 | 0.6947 | 0.2987 | 24.9052 | 3,394,545 | 46:02 |

JOINT-multi di riferimento (sez. 2): CNN x2 = 24.4904, LIIF x2 = 24.4012, bicubica x2 = 23.9766, vanilla x1 = 25.2874.

---

## 9. SR allenato sul RENDER frozen (decoupled-on-render) — images_4, x2, 10000 iter

**Esperimento:** `test/tools/render_upscaler.py` — l'SR riceve in input il **render 3DGS congelato** (non `downscale(GT)` pulito). Geometria frozen = 3DGS plain `images_8` x1 30k (rende a W/8; test x1 = 26.9112), renderizzata a `images_4/2`=W/8 e risalita a `images_4`=W/4. Stesso split `--eval` (169 train / 25 test).
**Comando:** `python3 test/tools/render_upscaler.py -m test/render_sr_frozen/3dgs_lr -s .../bicycle --images images_4 --eval --load_iteration 30000 --model <m> --scale_factor 2 --iterations 10000 --eval_every 1000`

TEST @10k:

| Modello | Params | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | Time |
|---|---|---|---|---|---|---|
| cnn (cnn_model_v3) | 0.18M | 24.526 | 0.7034 | 0.3005 | 25.304 | 06:14 |
| liif (LIIF_v2) | 0.20M | 24.431 | 0.7001 | 0.3011 | 25.206 | 09:34 |
| ve (LIIF_v2_VE) | 0.22M | 24.166 | 0.6908 | 0.3086 | 25.064 | 10:05 |

Allenare l'SR direttamente sul render **non chiude il gap**: tutti e tre a ~24.2–24.5 ≈ decoupled-on-clean (24.43, sez. 8) ≈ joint (24.49, sez. 2), sempre lontano dal tetto input pulito (29.21, sez. 1). Architettura irrilevante, VE ultimo. Il collo di bottiglia è l'informazione mancante nel render 3DGS (geometria), non il domain gap né l'upscaler.

---

## Ablation SH (view-dependence) — NON è il problema (11 set 2026)

Ipotesi testata: il colore view-dependent (armoniche sferiche) overfitta sulle 169 viste train e degrada le 25 test, affondando l'upscaler. Test: rilanciato il vanilla images_8 x1 30k con `--sh_degree 0`, poi SR-su-render frozen (cnn_v3) sulla geometria SH0.
Comandi: `python3 train.py -m test/render_sr_frozen/3dgs_lr_sh0 -s .../bicycle --images images_8 --eval --sh_degree 0 --iterations 30000 --disable_viewer`; poi `render_upscaler.py` con `--sh_degree 0 --load_iteration 30000 --model cnn`.

### Render 3DGS vanilla images_8, x1, 30k — SH3 vs SH0
| Geometria | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time |
|---|---|---|---|---|---|---|---|---|---|
| SH 3 (baseline) | 26.9112 | 0.8477 | 0.1408 | 27.7223 | 0.9157 | 0.1107 | 0.81 | 3.744.029 | 29:25 |
| SH 0 | 26.1976 | 0.8347 | 0.1545 | 26.6658 | 0.8975 | 0.1268 | 0.47 | 3.778.940 | 16:43 |

### SR-su-render frozen (cnn_model_v3, x2, 10k) su geometria SH0
| Geometria | TEST PSNR @10k | picco TEST | TEST SSIM | TEST LPIPS | TRAIN PSNR | Time |
|---|---|---|---|---|---|---|
| SH 3 (frozen) | 24.526 | 24.526 | 0.7034 | 0.3005 | 25.304 | 06:14 |
| SH 0 | 24.061 | 24.115 (@9k) | 0.6860 | 0.3145 | 24.537 | 06:15 |

**Lettura: spegnere l'SH peggiora** sia il render (−0.71 dB test) sia l'upscaled (−0.47 dB @10k), in proporzione. Il gap train-test si stringe (0.81→0.47): l'SH un po' overfitta davvero, ma il beneficio sul test supera l'overfit. La view-dependence **non è il collo di bottiglia**: il buco resta strutturale (informazione geometrica mancante sulle novel view).

---

## Error maps — l'upscaler REPLICA gli errori del render, non li corregge (11 set 2026)

Heatmap dell'errore su 10 viste test fisse (equispaziate, deterministiche), geometria frozen images_8 x1 30k **SH3** (test 26.9112). Tool: `test/tools/render_upscaler.py`, flag `--dump_dir` / `--dump_n` / `--clean_input` / `--render_vs_gt`. Ogni figura = tre pannelli affiancati + titolo con nome foto e PSNR, `vmax` heatmap condiviso (99° perc.).

**Cartelle immagini (da riportare in tesi):**
- `test/render_sr_frozen/err_maps_cnn` — cnn_model_v3, input = render, errore vs GT piena
- `test/render_sr_frozen/err_maps_plain` — CNN "neutra" `cnn_model_plain` (no canali edge/err, predice l'immagine intera, niente base bicubica), input = render
- `test/render_sr_frozen/err_maps_liif` — LIIF_v2, input = render
- `test/render_sr_frozen/err_maps_clean` — cnn_v3, input = `downscale(GT)` pulito (`--clean_input`)
- `test/render_sr_frozen/err_maps_render_vs_gt` — render_LR vs `downscale(GT)` a LR, **senza upscaler** (`--render_vs_gt`)

**Letture dalle mappe:**
1. cnn_v3, plain e LIIF danno mappe di errore **identiche** (stessi punti), pur con bias architetturali opposti. plain è un filo sotto di PSNR ma la mappa è la stessa → l'errore non lo decide l'architettura (tutti minimizzano la stessa MSE → stessa media condizionata `E[HR|render]`).
2. Input pulito (`downscale(GT)`): mappa **diversa**, errore molto minore → il muro è l'input, non l'upscaler (tetto isolate ~29.2).
3. render_vs_gt (senza upscaler): gli errori del render 3DGS a LR cadono **negli stessi punti** delle mappe post-upscaling. L'upscaler non corregge, **propaga**.

**Conclusione:** è un problema del **3DGS (render/geometria)**, non dell'upscaler, dimostrato alla fonte. Conferma visiva del collo di bottiglia geometria. I run plain/liif/clean erano diagnostici visivi; metriche consolidate già sopra (frozen 26.9112; SR-su-render cnn 24.526).

---

## Canali confidence (depth + alpha) — NON aiutano (11 set 2026)

CNN residuo-su-bicubica (`cnn_model_conf`) con due canali extra: depth (inverse) + alpha (opacità accumulata, render gaussiane bianche). Geometria frozen images_8 x1 30k SH3, SR-su-render, x2, 10k. Comando `render_upscaler.py --model conf`. Immagini: `test/render_sr_frozen/err_maps_conf`.

| Modello | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR |
|---|---|---|---|---|
| cnn (no conf, baseline) | 24.526 | 0.7034 | 0.3005 | 25.304 |
| conf (depth+alpha) | 24.559 | 0.7039 | 0.3014 | 25.323 |

**+0.033 dB = rumore.** depth e alpha sono derivati dalla stessa geometria bucata: dicono *dove* il render è debole ma non portano contenuto nuovo. Chiude la strada confidence; resta il multi-view/reference (informazione vera da viste vicine).

---

## Reference multi-view (viste vicine warpate) — NON aiuta (11 set 2026)

CNN residuo-su-bicubica (`cnn_model_ref`) con in input le K=2 viste train più vicine **warpate nel frame target** (reproiezione via depth + pose) + maschera. Warping precalcolato (geometria frozen). Geometria frozen images_8 x1 30k SH3, SR-su-render, x2, 10k. Comando `render_upscaler.py --model ref --ref_k 2`. Immagini: `test/render_sr_frozen/err_maps_ref`. Warp self-check: 21.11 dB (warping corretto).

| Modello | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR |
|---|---|---|---|---|
| cnn (baseline) | 24.526 | 0.7034 | 0.3005 | 25.304 |
| ref (2 viste vicine) | 24.502 | 0.7028 | 0.2993 | 25.280 |

**−0.024 dB = rumore**, nonostante il warp corretto. Il warp usa la stessa depth frozen sbagliata proprio dove serve: dove la geometria è buona il render era già buono, dove è rotta il reference arriva disallineato. Tutto passa attraverso la geometria. Caveat: testato solo multi-view geometry-based; RefSR ad attention non provato.

## CONCLUSIONE: la geometria è il tetto (capped)

Campagna SR-su-render frozen: upscaler intercambiabili → stesse mappe d'errore; "da zero" (MLP light field) collassa (13 dB); confidence +0.03 dB; reference multi-view −0.02 dB. **Nessun fix post-hoc lato upscaler chiude il gap.** Unica leva: migliorare la ricostruzione 3DGS a monte (densify, regolarizzazione depth/normal, ottimizzazione a LR). Tetto input pulito ~29.2 vs render ~24.5 → ~4.8 dB di geometria.

---

## Patch — dimensione della finestra di training (15 set 2026)

bicycle `images_8`, 30000 iter, **`patch_iterations=0`** (nessun warmup: tutto il training con la stessa patch dall'inizio). (scale factor da confermare)

**Cos'è una "patch"** (`--training_patch`, `--patch_iterations`): finestra di training più piccola. Si renderizza solo una **porzione** dell'immagine di lato pari alla frazione `training_patch`, con **offset casuale ad ogni iterazione**, e la loss si valuta **solo su quella patch** (`train.py:174-188`). `patch_iterations` è un warmup a immagine piena (qui 0 → disattivato). Numero patch = frazione: 1 = immagine intera, 0.9 = 90%, ecc.

**La patch tocca SOLO il training; l'eval è sempre sull'immagine intera** (`evaluate_dataset`, `train.py:823-863`: render del frame intero senza `patch_size`/`patch_offset`, GT piena) → i PSNR/SSIM/LPIPS sono comparabili tra patch diverse.

| Patch | Descrizione | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | NG | Time |
|---|---|---|---|---|---|---|---|---|---|
| 1 | immagine intera (nessuna patch) | 26.8599 | 0.8470 | 0.1398 | 27.7786 | 0.9149 | 0.1092 | 3.807.767 | 29:56 |
| 0.9 | 90% dell'immagine | 25.1759 | 0.7228 | 0.2718 | 24.8044 | 0.7864 | 0.2461 | 2.659.616 | 21:44 |
| 0.75 | 75% dell'immagine | 24.7131 | 0.6978 | 0.2875 | 23.6579 | 0.7499 | 0.2657 | 2.390.449 | 19:10 |
| 0.5 | 50% dell'immagine | 24.3543 | 0.6751 | 0.3235 | 22.9165 | 0.7178 | 0.3047 | 2.077.171 | 15:06 |
| 0.25 | 25% dell'immagine | 23.0210 | 0.5836 | 0.4371 | 21.0262 | 0.6019 | 0.4398 | 711.329 | 06:09 |
| 0.1 | 10% dell'immagine | 20.5972 | 0.4165 | 0.6279 | 18.1099 | 0.4260 | 0.6311 | 69.134 | 03:02 |

**Letture:** trend monotòno — più piccola la patch, peggio tutto. TEST PSNR 26.86 (patch 1) → 20.60 (patch 0.1), −6.3 dB; crollano gaussiane (3.81M → 69k) e tempo (29:56 → 03:02). Da patch 0.25 in giù il TRAIN scende **sotto** il TEST (train 21.03/18.11 vs test 23.02/20.60) e LPIPS train peggiore del test: la patch troppo piccola degrada la ricostruzione.

---

## Hardware

GPU: **NVIDIA A40 46 GB** (driver 535.161.08, CUDA 12.2), nodo `dev-hssh1`.

---

## VE come coordinata nell'encoder (al posto della griglia) — input pulito, images_4, x2, 10k (16 set 2026)

bicycle, `isolate_upscaler.py`, input LR = `downscale(GT)` pulito, x2, 10k iter, `hidden_dim=64 / mlp_hidden=64 / mlp_depth=3`, seed 0. Esperimento: nell'encoder LIIF **sostituire la griglia di coordinate `(x,y)` con il view encoding** (raggio camera→pixel), e togliere il VE dal decoder. Due varianti del VE: Fourier (24 canali) e raggio **grezzo** (3 canali, no Fourier).

| Variante | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS |
|---|---|---|---|---|---|---|
| LIIF plain (griglia, no VE) — rif., run precedente | 29.205 | 0.8650 | — | 29.467 | 0.8958 | — |
| LIIF + VE nel **decoder** (Fourier) | 28.933 | 0.8593 | — | 29.115 | 0.8904 | — |
| VE al posto della griglia, **encoder, Fourier** (24 ch) | 27.978 | 0.8328 | 0.2071 | 28.230 | 0.8722 | 0.1765 |
| VE al posto della griglia, **encoder, raw** (3 ch) | 28.264 | 0.8394 | 0.2019 | 28.692 | 0.8807 | 0.1691 |

Note: plain e VE-decoder **senza LPIPS** (run precedenti all'aggiunta della metrica in `isolate_upscaler.py`). Il plain 29.205/29.467 viene dalla sez. *Input pulito vs render* (stavolta non ri-lanciato A/B pulito: il run è stato interrotto).

**Letture:**
- **Ogni variante VE perde sul plain, su TRAIN *e* TEST** → il VE non aiuta nemmeno la memorizzazione (train-only).
- **Sostituire la griglia col VE PEGGIORA.** La griglia `(x,y)` è una coordinata **consistente tra le viste** (stesso pixel = stesso valore in ogni vista); il VE è **view-dependent** (stesso pixel = raggio diverso per vista) → coordinata instabile. In versione Fourier è pure ad alta frequenza/entangled.
- **Raw (3 ch) > Fourier (24 ch)** di +0.29 dB test / +0.46 train (tolto l'entanglement Fourier), ma resta **sotto il VE-decoder e ben sotto il plain**.
- Conferma **VE RULED OUT**, ora anche come segnale di coordinata nell'encoder. Coerente con `geometry-is-bottleneck`.

---

## Dataset 4k — solo CNN, riduzioni x2/x4/x8 (17 set 2026)

bicycle, immagini piene `images/` (**4946×3286**, "4k"), `-r 1`, `--use_cnn_model --cnn_arch cnn` (`cnn_model_v3`), 30000 iter, `--data_device cpu`. Render a 1/scale_factor, upscale CNN a piena risoluzione. FPS: 100 render ripetuti sul test (warmup 3), forward puro con `torch.cuda.synchronize()`.

| scale_factor | TEST PSNR | TEST SSIM | TEST LPIPS | TEST FPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | NG | Time |
|---|---|---|---|---|---|---|---|---|---|
| x2 | 24.2656 | 0.7222 | 0.4210 | 5.38 | 24.0210 | 0.8013 | 0.3850 | 4.128.683 | 5:28:26 |
| x4 | 24.4273 | 0.7200 | 0.4036 | 15.11 | 24.6070 | 0.8000 | 0.3650 | 4.337.776 | 2:24:07 |
| x8 | 23.7854 | 0.6649 | 0.4780 | 27.58 | 24.1771 | 0.7449 | 0.4279 | 3.388.082 | 1:31:03 |

---

## Canale confidence = USO per-gaussiana (conteggio visibilità) — NON aiuta (19 set 2026)

Idea nuova (diversa dalla confidence depth+alpha): dare all'upscaler un canale extra = mappa dell'**uso per-gaussiana** = conteggio di visibilità multi-vista di ogni gaussiana, renderizzato via `override_color` (dirottando lo slot colore del rasterizzatore) e allineato all'LR. Conteggio fatto sulle **sole viste train** (niente leak dal test). Implementato su `cnn_model_v3` con flag `use_conf` (+1 canale encoder) e `--use_confidence` (in `train.py` per il joint, in `test/tools/render_upscaler.py` per il frozen).

**Regime JOINT (geometria in training)** — bicycle `images_8`, x2, 30k, `--use_cnn_model --cnn_arch cnn`:

| Config | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | FPS | NG |
|---|---|---|---|---|---|---|---|---|
| base (no conf) | 24.5621 | 0.6933 | 0.2906 | 24.9212 | 0.7825 | 0.2491 | 77.1 | 2.041.262 |
| confidence | 24.5811 | 0.6925 | 0.2904 | 25.0094 | 0.7825 | 0.2477 | 53.6 | 2.051.227 |

**Δ test = +0.019 dB = rumore** (SSIM un filo peggio). Migliora un filo il train (+0.088) → il gap train↔test si allarga. Costo FPS −30% (render extra per iter). NB: `images_8 x2` rende la geometria a W/16, punto operativo più basso dei run `images_4` (numeri non comparabili con quelli sotto).

**Regime FROZEN (SR-su-render)** — geometria frozen images_8 x1 30k SH3 (test 26.9112), bicycle `images_4`, x2, 10k, `render_upscaler.py --model cnn [--use_confidence]`:

| Config | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR |
|---|---|---|---|---|
| base (no conf) | 24.526 | 0.7034 | 0.3005 | 25.304 |
| confidence | 24.548 | 0.7036 | 0.3001 | 25.321 |

**Δ test = +0.022 dB = rumore.** ATTENZIONE: alla config *sbagliata* `images_8 x2` (render a W/16, degradato) la confidence sembrava dare **+0.56 dB** — artefatto del render degradato (più "zona a bassa confidence" da sfruttare); alla config corretta `images_4 x2` (render a W/8, base nota 24.526) il guadagno **evapora**. Coerente con `error-maps-render-vs-upscaler`: l'uso per-gaussiana è derivato dalla stessa geometria bucata, segnala *dove* il render è debole ma non porta contenuto nuovo. Si allinea a tutte le altre leve post-hoc lato upscaler (confidence depth+alpha +0.03, reference −0.02): rumore. Conferma `geometry-is-bottleneck`. Unico upgrade teorico rimasto = peso di blending `α·T` reale invece del conteggio (richiede modifica CUDA), atteso comunque rumore.

---

## Confronto multi-scena: 3DGS nativo vs bicubica vs CNN — mip-NeRF360 (20 set 2026)

Batch non presidiato (`run_batch.sh`), tutte e 9 le scene mip-NeRF360, **images_4, 30k iter**, harness
interno (stessi numeri per tutti, NON valori del paper). Tre metodi per scena:
- **3DGS x1**: vanilla, render a risoluzione nativa images_4 (W/8). Riferimento.
- **bicubica x2**: render a W/16, upscale bicubico ×2 (nessun parametro appreso, `--cnn_arch bicubic`).
- **CNN x2**: render a W/16, upscale con `cnn_model_v3` (`--cnn_arch cnn --scale_factor 2`), joint.

Colonne: TEST = viste test, TRAIN = viste train (PSNR/SSIM/LPIPS), NG = n° gaussiane, Time = training, FPS = render test.

| Scena | Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | 3DGS x1 | 25.2993 | 0.7672 | 0.2366 | 25.5738 | 0.8500 | 0.2056 | 4.892.182 | 46:48 | 41.78 |
| bicycle | bicubica x2 | 23.9986 | 0.6585 | 0.3299 | 24.2887 | 0.7501 | 0.2879 | 3.366.248 | 29:05 | 64.98 |
| bicycle | CNN x2 | 24.4580 | 0.6948 | 0.2968 | 24.6875 | 0.7868 | 0.2546 | 3.328.628 | 40:11 | 41.20 |
| bonsai | 3DGS x1 | 32.7831 | 0.9560 | 0.1419 | 34.1584 | 0.9673 | 0.1156 | 1.076.072 | 14:24 | 185.68 |
| bonsai | bicubica x2 | 30.1218 | 0.9070 | 0.2052 | 30.9865 | 0.9190 | 0.1836 | 872.182 | 11:33 | 182.95 |
| bonsai | CNN x2 | 30.9632 | 0.9268 | 0.1711 | 32.1567 | 0.9405 | 0.1483 | 874.496 | 16:21 | 103.14 |
| counter | 3DGS x1 | 29.4696 | 0.9217 | 0.1552 | 32.2536 | 0.9502 | 0.1227 | 995.608 | 15:55 | 149.76 |
| counter | bicubica x2 | 27.3883 | 0.8386 | 0.2568 | 29.1059 | 0.8752 | 0.2193 | 565.495 | 09:46 | 223.72 |
| counter | CNN x2 | 28.2734 | 0.8724 | 0.2120 | 30.7105 | 0.9104 | 0.1721 | 567.860 | 14:54 | 115.12 |
| flowers | 3DGS x1 | 21.5986 | 0.6061 | 0.3669 | 24.4798 | 0.7652 | 0.2636 | 2.870.751 | 32:08 | 80.93 |
| flowers | bicubica x2 | 21.4582 | 0.5662 | 0.4101 | 23.7354 | 0.7037 | 0.3217 | 2.183.707 | 21:13 | 103.37 |
| flowers | CNN x2 | 21.3648 | 0.5708 | 0.3895 | 23.8796 | 0.7185 | 0.2959 | 2.199.537 | 32:43 | 53.25 |
| garden | 3DGS x1 | 27.4119 | 0.8668 | 0.1234 | 31.2483 | 0.9271 | 0.0959 | 4.161.119 | 45:52 | 50.78 |
| garden | bicubica x2 | 25.2805 | 0.7117 | 0.2803 | 27.0770 | 0.7473 | 0.2598 | 1.964.020 | 21:16 | 101.19 |
| garden | CNN x2 | 25.6690 | 0.7547 | 0.2339 | 27.9825 | 0.8005 | 0.2126 | 1.952.983 | 33:15 | 51.97 |
| kitchen | 3DGS x1 | 32.2429 | 0.9486 | 0.0873 | 35.5626 | 0.9762 | 0.0570 | 1.523.037 | 20:32 | 120.19 |
| kitchen | bicubica x2 | 27.8596 | 0.8025 | 0.2391 | 28.3624 | 0.8193 | 0.2196 | 1.068.428 | 14:53 | 121.78 |
| kitchen | CNN x2 | 29.6141 | 0.8849 | 0.1634 | 30.7364 | 0.9086 | 0.1433 | 1.066.145 | 19:38 | 80.44 |
| room | 3DGS x1 | 32.5399 | 0.9451 | 0.1752 | 36.5725 | 0.9658 | 0.1702 | 1.139.057 | 15:53 | 162.90 |
| room | bicubica x2 | 29.8631 | 0.8875 | 0.2714 | 32.6464 | 0.9047 | 0.2771 | 661.909 | 09:54 | 257.66 |
| room | CNN x2 | 30.8132 | 0.9098 | 0.2254 | 34.1669 | 0.9283 | 0.2286 | 661.331 | 14:24 | 123.14 |
| stump | 3DGS x1 | 26.6776 | 0.7722 | 0.2497 | 31.3754 | 0.9120 | 0.1648 | 4.224.803 | 38:31 | 60.04 |
| stump | bicubica x2 | 25.8909 | 0.7014 | 0.3201 | 29.0489 | 0.8344 | 0.2366 | 3.213.941 | 26:17 | 81.06 |
| stump | CNN x2 | 25.9883 | 0.7205 | 0.3009 | 30.2859 | 0.8715 | 0.2060 | 3.227.987 | 37:53 | 46.52 |
| treehill | 3DGS x1 | 22.6855 | 0.6352 | 0.3751 | 22.4207 | 0.8057 | 0.2627 | 3.281.894 | 35:21 | 67.30 |
| treehill | bicubica x2 | 22.6490 | 0.5834 | 0.4294 | 22.7203 | 0.7496 | 0.3194 | 2.719.385 | 24:30 | 84.26 |
| treehill | CNN x2 | 22.4096 | 0.5918 | 0.4068 | 22.7950 | 0.7746 | 0.2873 | 2.713.628 | 35:52 | 47.44 |

**Lettura.** Il 3DGS nativo x1 vince su TUTTE le scene e su tutte e tre le metriche di test: rendere a
risoluzione piena batte "render a bassa risoluzione + upscale". La CNN x2 batte la bicubica x2 su 7
scene su 9 (pari/inferiore solo su flowers e treehill, entro rumore) — l'upscaler appreso aiuta rispetto
al bicubico, ma non recupera il gap verso il render nativo. La CNN usa meno gaussiane del 3DGS nativo
(render più piccolo) ma paga FPS più bassi del bicubico (costo della rete). Conferma trasversale di
[[geometry-is-bottleneck]]: il collo di bottiglia è la geometria/risoluzione del render, non l'upscaler.

## Confronto multi-scena: 3DGS nativo vs bicubica vs CNN — mip-NeRF360, images_2 x4 (20-21 set 2026)

Batch non presidiato (`run_batch.sh` con `IMAGES=images_2 SCALE=4`), tutte e 9 le scene mip-NeRF360,
**images_2, 30k iter**, harness interno (stessi numeri per tutti, NON valori del paper). Valori FINALI
@30000 iter (ogni log ha due blocchi: @7000 scartato, @30000 in tabella). Tre metodi per scena:
- **3DGS x1**: vanilla, render a risoluzione nativa images_2 (W/4). Riferimento.
- **bicubica x4**: render a W/16, upscale bicubico ×4 (nessun parametro appreso, `--cnn_arch bicubic`).
- **CNN x4**: render a W/16, upscale con `cnn_model_v3` (`--cnn_arch cnn --scale_factor 4`), joint.

Colonne: TEST = viste test, TRAIN = viste train (PSNR/SSIM/LPIPS), NG = n° gaussiane, Time = training, FPS = render test.

| Scena | Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | 3DGS x1 | 25.1620 | 0.7466 | 0.2748 | 25.0858 | 0.8275 | 0.2446 | 4.735.623 | 55:47 | 36.71 |
| bicycle | bicubica x4 | 22.9403 | 0.5391 | 0.4613 | 22.9056 | 0.6282 | 0.4160 | 2.561.515 | 23:47 | 83.85 |
| bicycle | CNN x4 | 23.3340 | 0.5711 | 0.4161 | 23.5598 | 0.6681 | 0.3665 | 2.563.369 | 29:11 | 59.83 |
| bonsai | 3DGS x1 | 32.2577 | 0.9425 | 0.2607 | 33.6258 | 0.9525 | 0.2285 | 1.068.754 | 29:42 | 124.20 |
| bonsai | bicubica x4 | 29.2757 | 0.8656 | 0.3470 | 29.9538 | 0.8741 | 0.3215 | 810.997 | 12:48 | 193.97 |
| bonsai | CNN x4 | 30.0850 | 0.8918 | 0.3109 | 31.1296 | 0.9040 | 0.2809 | 818.686 | 18:10 | 102.01 |
| counter | 3DGS x1 | 29.0608 | 0.9100 | 0.2616 | 31.6992 | 0.9368 | 0.2377 | 1.082.512 | 35:08 | 92.07 |
| counter | bicubica x4 | 27.3677 | 0.8234 | 0.3770 | 29.2101 | 0.8604 | 0.3445 | 612.119 | 12:04 | 191.92 |
| counter | CNN x4 | 27.8428 | 0.8445 | 0.3417 | 30.2102 | 0.8837 | 0.3075 | 617.415 | 17:20 | 100.34 |
| flowers | 3DGS x1 | 21.4925 | 0.5882 | 0.3901 | 24.0843 | 0.7423 | 0.2915 | 2.834.645 | 39:35 | 74.40 |
| flowers | bicubica x4 | 20.8302 | 0.4655 | 0.5026 | 22.3322 | 0.5665 | 0.4325 | 1.477.811 | 16:25 | 139.70 |
| flowers | CNN x4 | 20.7866 | 0.4804 | 0.4689 | 22.6481 | 0.5987 | 0.3905 | 1.536.668 | 22:00 | 82.62 |
| garden | 3DGS x1 | 27.3048 | 0.8560 | 0.1442 | 31.0395 | 0.9175 | 0.1177 | 4.302.877 | 55:05 | 45.10 |
| garden | bicubica x4 | 23.9533 | 0.5688 | 0.4252 | 25.3667 | 0.5957 | 0.4109 | 1.385.194 | 17:07 | 124.11 |
| garden | CNN x4 | 24.4309 | 0.6120 | 0.3658 | 26.1507 | 0.6474 | 0.3483 | 1.389.166 | 22:07 | 79.05 |
| kitchen | 3DGS x1 | 31.2996 | 0.9284 | 0.1567 | 34.3237 | 0.9635 | 0.1272 | 1.591.522 | 42:16 | 73.74 |
| kitchen | bicubica x4 | 27.1304 | 0.7489 | 0.3459 | 27.5418 | 0.7622 | 0.3420 | 941.903 | 15:07 | 145.48 |
| kitchen | CNN x4 | 28.5247 | 0.8280 | 0.2821 | 29.4425 | 0.8475 | 0.2784 | 958.321 | 20:37 | 85.45 |
| room | 3DGS x1 | 31.6132 | 0.9210 | 0.2932 | 35.3608 | 0.9373 | 0.2898 | 1.302.227 | 36:32 | 86.88 |
| room | bicubica x4 | 29.5951 | 0.8605 | 0.3926 | 32.0288 | 0.8667 | 0.3970 | 683.457 | 11:29 | 241.44 |
| room | CNN x4 | 30.3872 | 0.8761 | 0.3555 | 33.0631 | 0.8829 | 0.3595 | 677.912 | 17:09 | 114.13 |
| stump | 3DGS x1 | 26.6284 | 0.7655 | 0.2837 | 30.6792 | 0.8948 | 0.2103 | 4.023.436 | 43:44 | 57.19 |
| stump | bicubica x4 | 25.2322 | 0.6366 | 0.4213 | 27.8692 | 0.7621 | 0.3506 | 2.897.716 | 24:07 | 84.26 |
| stump | CNN x4 | 25.3130 | 0.6512 | 0.3861 | 28.7382 | 0.7926 | 0.3064 | 2.778.048 | 28:42 | 62.72 |
| treehill | 3DGS x1 | 22.6609 | 0.6353 | 0.4042 | 21.6656 | 0.7821 | 0.3059 | 3.020.634 | 41:47 | 64.30 |
| treehill | bicubica x4 | 22.3552 | 0.5217 | 0.5333 | 21.5690 | 0.6497 | 0.4364 | 2.113.776 | 19:48 | 108.60 |
| treehill | CNN x4 | 22.2209 | 0.5300 | 0.4929 | 21.9036 | 0.6752 | 0.3919 | 2.087.636 | 25:00 | 72.21 |

**Lettura.** Il 3DGS nativo x1 vince su TUTTE le scene e su tutte le metriche di test. La CNN x4 batte
la bicubica x4 su 7 scene su 9 (perde di poco solo su flowers PSNR e treehill, entro rumore) — l'upscaler
appreso aiuta rispetto al bicubico, ma non recupera il gap verso il render nativo, che a x4 è più largo
del batch images_4/x2 (es. garden −2.9 dB, kitchen −2.8 dB): salendo il fattore di riduzione il muro
cresce. Conferma trasversale di [[geometry-is-bottleneck]].

## 3DGS nativo a PIENA risoluzione 4k — bicycle (21 set 2026)

bicycle, immagini piene `images/` (**4946×3286**, "4k"), `-r 1`, `--data_device cpu`, `--eval`, **x1
senza upscaler** (vanilla), 30000 iter, GPU A40. Colma il buco "3DGS nativo a 4k" (prima a 4k avevamo
solo la CNN). Comando: `bash run_batch_4k.sh bicycle`. Valori FINALI @30000 (il blocco @7000 nel log è
intermedio, scartato).

| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|---|---|
| 3DGS nativo x1 (4k) | 23.8474 | 0.6978 | 0.4788 | 23.3252 | 0.7708 | 0.4360 | 2.777.350 | 4:28:58 | 11.90 |

Confermato 4k reale: `utils/camera_utils.py:43-44`, con `-r 1` usa `orig_w/orig_h` pieni; il cap a
1600px scatta solo con `-r -1`. NG più basso dei run a risoluzione ridotta (`images_4` x1 = 4.89M)
perché la loss è mediata sui pixel: a 4k (~64× più pixel) il gradiente per-gaussiana è diluito → densify
meno aggressiva.

**Confronto a 4k (stessa GT piena, metriche confrontabili) — nativo vs CNN** (CNN dalla sez. "Dataset 4k"):

| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | FPS | NG | Time |
|---|---|---|---|---|---|---|
| 3DGS nativo x1 | 23.8474 | 0.6978 | 0.4788 | 11.90 | 2.777.350 | 4:28:58 |
| CNN x2 (render W/2→4k) | 24.2656 | 0.7222 | 0.4210 | 5.38 | 4.128.683 | 5:28:26 |
| CNN x4 (render W/4→4k) | 24.4273 | 0.7200 | 0.4036 | 15.11 | 4.337.776 | 2:24:07 |
| CNN x8 (render W/8→4k) | 23.7854 | 0.6649 | 0.4780 | 27.58 | 3.388.082 | 1:31:03 |

**Ribaltamento rispetto ai batch a bassa risoluzione:** a 4k la CNN x2 e x4 **battono** il nativo
(+0.4 / +0.6 dB, LPIPS migliore), l'opposto di `images_4`/`images_2` dove il nativo vinceva sempre. A
piena risoluzione il nativo è sotto-densificato (2.78M, loss media-diluita), mentre la CNN renderizza a
risoluzione ridotta — dove densifica bene (4.1-4.3M) — e risale: "render basso + upscale" diventa
vantaggioso al crescere della risoluzione target. Punto migliore x4 (qualità top *e* più veloce del
nativo); x8 riduce troppo e ricade sotto. Bicubica 4k in corso (`run_batch_4k_bic.sh`).

## Bicubica a PIENA risoluzione 4k — bicycle (22 set 2026)

bicycle, immagini piene `images/` (**4946×3286**, "4k"), `-r 1`, `--data_device cpu`, `--eval`,
`--use_cnn_model --cnn_arch bicubic`, riduzioni x2/x4/x8 (render a W/scale → upscale bicubico a piena
risoluzione), 30000 iter, GPU A40. Comando: `bash run_batch_4k_bic.sh` (x4/x8 rilanciati e conclusi
il 22 set). Completa la riga mancante del confronto 4k (prima avevamo solo nativo + CNN). Valori
FINALI @30000.

| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|---|---|
| Bicubica x2 | 24.3190 | 0.7239 | 0.4198 | 24.2027 | 0.8031 | 0.3829 | 4.130.002 | 2:23:15 | 20.92 |
| Bicubica x4 | 24.4786 | 0.7182 | 0.4183 | 24.4810 | 0.7955 | 0.3803 | 4.366.400 | 1:29:30 | 31.00 |
| Bicubica x8 | 23.3653 | 0.6508 | 0.5234 | 23.6558 | 0.7293 | 0.4721 | 3.404.386 | 1:11:54 | 44.02 |

**Confronto 4k completo (stessa GT piena) — nativo vs bicubica vs CNN:**

| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | FPS | NG | Time |
|---|---|---|---|---|---|---|
| 3DGS nativo x1 | 23.8474 | 0.6978 | 0.4788 | 11.90 | 2.777.350 | 4:28:58 |
| Bicubica x2 | 24.3190 | 0.7239 | 0.4198 | 20.92 | 4.130.002 | 2:23:15 |
| CNN x2 | 24.2656 | 0.7222 | 0.4210 | 5.38 | 4.128.683 | 5:28:26 |
| Bicubica x4 | 24.4786 | 0.7182 | 0.4183 | 31.00 | 4.366.400 | 1:29:30 |
| CNN x4 | 24.4273 | 0.7200 | 0.4036 | 15.11 | 4.337.776 | 2:24:07 |
| Bicubica x8 | 23.3653 | 0.6508 | 0.5234 | 44.02 | 3.404.386 | 1:11:54 |
| CNN x8 | 23.7854 | 0.6649 | 0.4780 | 27.58 | 3.388.082 | 1:31:03 |

**Letture:** a 4k la **bicubica è sorprendentemente competitiva**. Su PSNR batte la CNN a x2 e x4
(x4 bicubica 24.4786 = migliore assoluto, sopra CNN x4 24.4273) ed entrambe battono il nativo
(23.8474). Ma la **CNN vince su LPIPS** a x4 (0.4036 vs 0.4183) e nettamente a x8 (0.4780 vs 0.5234):
dettaglio percettivo migliore anche a PSNR pari/inferiore. A **x8** la CNN torna sopra la bicubica su
tutte e tre le metriche → l'upscaler appreso conta di più al crescere del fattore. La bicubica è più
veloce (nessuna rete: FPS più alti e training più corto). Conferma il ribaltamento "render basso +
upscale > nativo" a piena risoluzione, ma mostra che gran parte del guadagno su PSNR è recuperabile
anche col solo bicubico; il valore aggiunto della CNN è percettivo (LPIPS) e ai fattori alti.

## Feature apprese per-gaussiana (neural feature splatting) — sweep F, bonsai (26 set 2026)

Idea: ogni gaussiana porta F **feature apprese** (`_feat`, init 0, lr = `feature_lr`), rese a LR con
`sigmoid(_feat)` via `override_color` in ceil(F/3) passate del rasterizzatore (kernel a 3 canali,
nessuna modifica CUDA) e date in input alla CNN come canali extra, oltre all'RGB. Nelle passate delle
feature la geometria è **detached**: la loss SR allena solo feature + CNN, la geometria resta quella
della base (NG ~identico in tutti i run → A/B pulito). A differenza della confidence (derivata dalla
geometria) qui l'informazione è **contenuto nuovo appreso**. Flag `--num_feats F` (0 = base).

bonsai `images_4`, x2, 30k, `--use_cnn_model --cnn_arch cnn` (`cnn_model_v3`). Sweep:
`FEATS="0 3 6 9 12 18 24" bash test/feat_sweep.sh` (log e CSV in `test/feat_sweep/`). Δ = vs F=0 dello
sweep; gap = TRAIN PSNR − TEST PSNR.

| F | TEST PSNR | TEST SSIM | TEST LPIPS | Δ PSNR | Δ SSIM | Δ LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time* | FPS* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 30.9327 | 0.9277 | 0.1716 | — | — | — | 32.1705 | 0.9405 | 0.1497 | 1.238 | 877.231 | 16:28 | 102.83 |
| 3 | 31.3792 | 0.9358 | 0.1601 | +0.4465 | +0.0081 | −0.0115 | 32.7492 | 0.9495 | 0.1368 | 1.370 | 873.853 | 21:01 | 76.47 |
| 6 | 31.3441 | 0.9360 | 0.1580 | +0.4114 | +0.0083 | −0.0136 | 32.9548 | 0.9517 | 0.1336 | 1.611 | 869.857 | 25:33 | 60.16 |
| 9 | 31.4629 | 0.9382 | 0.1541 | +0.5302 | +0.0105 | −0.0175 | 33.0578 | 0.9538 | 0.1292 | 1.595 | 877.970 | 30:02 | 49.74 |
| 12 | 31.5784 | 0.9392 | 0.1564 | +0.6457 | +0.0115 | −0.0152 | 33.1886 | 0.9548 | 0.1306 | 1.610 | 870.253 | 34:48 | 42.65 |
| 18 | 31.6135 | 0.9402 | 0.1518 | +0.6808 | +0.0125 | −0.0198 | 33.3297 | 0.9566 | 0.1251 | 1.716 | 870.431 | 44:22 | 32.61 |
| 24 | 31.6068 | 0.9418 | 0.1519 | +0.6741 | +0.0141 | −0.0197 | 33.5047 | 0.9577 | 0.1247 | 1.898 | 873.837 | 55:08 | 26.46 |

**\* Time e FPS per F>0 NON sono comparabili**: misurati sul prototipo che rende le feature in
ceil(F/3) passate del rasterizzatore a 3 canali, **senza modifica al kernel CUDA**. Con un kernel a
`NUM_CHANNELS=F` (una passata sola) proiezione+sort si farebbero una volta → training molto più veloce
e FPS vicino al base. Sono quindi un **lower bound pessimista** del costo reale, non la velocità
dell'implementazione finale. Solo la riga **F=0** ha Time/FPS onesti (le feature sono un no-op). Le
metriche di qualità (PSNR/SSIM/LPIPS) sono invece identiche al kernel fuso e pienamente comparabili.

Riferimenti bonsai dal batch multi-scena (stesso harness): 3DGS x1 nativo 32.7831 / 0.9560 / 0.1419;
CNN x2 30.9632 / 0.9268 / 0.1711; bicubica x2 30.1218 / 0.9070 / 0.2052. Run singolo precedente
F=12 (fuori sweep): 31.4930 / 0.9399 / 0.1561, TRAIN 33.2072 / 0.9548 / 0.1305, NG 874.671, 34:39,
FPS 42.77.

**Rumore run-to-run:** 0.03 dB (F=0 sweep vs CNN x2 batch) e 0.09 dB (F=12 sweep vs run singolo).

**Letture:**
- **Prima leva che batte il rumore**: fino a **+0.68 dB** PSNR, con SSIM e LPIPS che migliorano insieme.
- **Crescita NON lineare, satura**: F=3 dà già +0.45 (~2/3 del guadagno); lenta fino a F=12–18
  (+0.65/+0.68); F=24 = plateau (+0.67). Livelli distinguibili oltre il rumore: 0 / ~3–9 / ~12–24.
- Oltre F=12 il test è fermo ma il gap train–test cresce (1.24 → 1.90): la capacità extra va in
  memorizzazione delle viste train.
- Gap verso il 3DGS nativo x1 ridotto al massimo del 37% (−1.85 → −1.17 dB), sempre sotto il nativo.
- Costo lineare nel numero di passate: Time 16→55 min, FPS 103→26 (F=0→24). Alzare `NUM_CHANNELS`
  (una passata sola) lo ridurrebbe.
- Scelta pratica: **F=3** (1 passata, miglior qualità/costo) o **F=12** (vicino al plateau).
- Caveat: una sola scena, con geometria buona. Da verificare su bicycle (limite = geometria, vedi
  [[geometry-is-bottleneck]]).

## Feature apprese per-gaussiana — sweep F, bonsai images_2 x4 (27 set 2026)

Stessa leva della sezione precedente (`--num_feats F`, `_feat` reso via `override_color`, geometria
detached), ma a fattore più aggressivo: bonsai `images_2`, **x4**, 30k, `--use_cnn_model --cnn_arch cnn`
(`cnn_model_v3`). Sweep: `SCENE=bonsai IMAGES=images_2 SCALE=4 FEATS="0 3 6 9 12 18 24" bash
test/feat_sweep.sh` (run `bonsai_i2_x4_f<F>`, log e CSV in `test/feat_sweep/`). Δ = vs F=0 dello
sweep; gap = TRAIN PSNR − TEST PSNR.

| F | TEST PSNR | TEST SSIM | TEST LPIPS | Δ PSNR | Δ SSIM | Δ LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time* | FPS* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 30.0767 | 0.8918 | 0.3101 | — | — | — | 31.1111 | 0.9039 | 0.2805 | 1.034 | 818.316 | 18:18 | 100.67 |
| 3 | 30.4307 | 0.9012 | 0.3008 | +0.3540 | +0.0094 | −0.0093 | 31.6220 | 0.9150 | 0.2699 | 1.191 | 820.858 | 22:56 | 77.54 |
| 6 | 30.5164 | 0.9044 | 0.2971 | +0.4397 | +0.0126 | −0.0130 | 31.7801 | 0.9181 | 0.2650 | 1.264 | 813.622 | 27:11 | 59.32 |
| 9 | 30.4459 | 0.9079 | 0.2945 | +0.3692 | +0.0161 | −0.0156 | 31.9411 | 0.9222 | 0.2611 | 1.495 | 819.991 | 31:24 | 51.75 |
| 12 | 30.6336 | 0.9087 | 0.2944 | +0.5569 | +0.0169 | −0.0157 | 32.0282 | 0.9233 | 0.2607 | 1.395 | 821.562 | 35:45 | 43.51 |
| 18 | 30.5854 | 0.9092 | 0.2917 | +0.5087 | +0.0174 | −0.0184 | 32.2175 | 0.9260 | 0.2567 | 1.632 | 833.564 | 45:06 | 32.45 |
| 24 | 30.6994 | 0.9120 | 0.2892 | +0.6227 | +0.0202 | −0.0209 | 32.2585 | 0.9276 | 0.2542 | 1.559 | 823.923 | 55:18 | 27.58 |

**\* Time e FPS per F>0 NON comparabili** (stesso caveat della sezione images_4 x2: prototipo a
ceil(F/3) passate, kernel 3 canali, lower bound pessimista; solo F=0 è onesto). PSNR/SSIM/LPIPS sono
comparabili.

Riferimenti bonsai dal batch multi-scena, images_2 x4 (stesso harness): CNN x4 30.0850 / 0.8918 /
0.3109 (≈ il nostro F=0 → rumore ~0.01 dB); bicubica x4 29.2757; 3DGS x1 nativo 32.2577.

**Letture:**
- Le feature **battono il rumore anche a x4**: guadagno reale già da F=3 (+0.35 dB), plateau ~**+0.5–0.6
  dB** verso F=12–24. Coerente con images_4 x2 (lì plateau +0.68), un filo più basso a fattore x4.
- SSIM e LPIPS migliorano in modo monotono con F (a differenza del PSNR che ondeggia col rumore),
  segno che il contenuto appreso aiuta la qualità percettiva in modo stabile.
- Miglior punto: **F=24** (+0.62 dB, SSIM/LPIPS migliori); **F=12** quasi lì (+0.56) a metà costo;
  **F=3** la scelta "1 passata" economica.
- Gap verso 3DGS nativo x1 (32.2577) resta ampio (−2.18 → −1.56 dB): a x4 il limite geometria/render
  pesa di più, le feature lo attenuano ma non lo chiudono.


## Feature apprese per-gaussiana — sweep F, bicycle images_4 x2 (28 set 2026)

Stessa leva delle sezioni precedenti (`--num_feats F`, `_feat` reso via `override_color`, geometria
detached), applicata alla scena outdoor con geometria "difficile": bicycle `images_4`, **x2**, 30k,
`--use_cnn_model --cnn_arch cnn` (`cnn_model_v3`). Run `bicycle_f<F>`, log e CSV in
`test/feat_sweep/` (`bicycle_results.csv`). Δ = vs F=0 dello sweep; gap = TRAIN PSNR − TEST PSNR.

| F | TEST PSNR | TEST SSIM | TEST LPIPS | Δ PSNR | Δ SSIM | Δ LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time* | FPS* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 24.4809 | 0.6949 | 0.2966 | — | — | — | 24.8193 | 0.7887 | 0.2506 | 0.3384 | 3.362.728 | 40:39 | 41.04 |
| 3 | 24.5181 | 0.7008 | 0.2911 | +0.0372 | +0.0059 | −0.0055 | 25.1304 | 0.8006 | 0.2464 | 0.6123 | 3.366.800 | 49:46 | 31.22 |
| 6 | 24.5408 | 0.7034 | 0.2884 | +0.0599 | +0.0085 | −0.0082 | 25.1947 | 0.8072 | 0.2379 | 0.6539 | 3.357.341 | 1:00:06 | 24.91 |
| 9 | 24.5174 | 0.7040 | 0.2878 | +0.0365 | +0.0091 | −0.0088 | 25.2750 | 0.8124 | 0.2355 | 0.7576 | 3.377.035 | 1:09:47 | 21.18 |
| 12 | 24.4812 | 0.7045 | 0.2872 | +0.0003 | +0.0096 | −0.0094 | 25.4604 | 0.8177 | 0.2305 | 0.9792 | 3.341.329 | 1:19:29 | 18.39 |
| 18 | 24.4408 | 0.7033 | 0.2879 | −0.0401 | +0.0084 | −0.0087 | 25.5175 | 0.8220 | 0.2281 | 1.0767 | 3.348.105 | 1:41:40 | 14.28 |
| 24 | 24.4417 | 0.7017 | 0.2868 | −0.0392 | +0.0068 | −0.0098 | 25.6575 | 0.8264 | 0.2235 | 1.2158 | 3.376.947 | 2:06:20 | 11.72 |

**\* Time e FPS per F>0 NON comparabili** (stesso caveat delle sezioni precedenti: prototipo a
ceil(F/3) passate, kernel 3 canali, lower bound pessimista; solo F=0 è onesto). PSNR/SSIM/LPIPS sono
comparabili.

**Letture:**
- **Nessun miglioramento reale sul test.** Il PSNR è piatto: picco a F=6 (+0.06 dB, cioè rumore), poi
  cala fin sotto il baseline (F=18/24 ≈ −0.04 dB). SSIM/LPIPS test guadagnano solo frazioni di
  millesimo (best SSIM F=12 +0.0096, best LPIPS F=24 −0.0098): non significativi.
- **Il TRAIN sale monotòno con F** (PSNR 24.82→25.66, SSIM/LPIPS in continuo miglioramento) e il gap
  train−test cresce da 0.34 a 1.22 → le feature aggiungono capacità che finisce in **overfitting**,
  non in generalizzazione.
- Contrasto netto con bonsai (i4 x2 e i2 x4), dove le feature davano +0.5–0.7 dB reali: lì la
  geometria è buona, qui su bicycle il collo di bottiglia è la geometria/render (vedi
  [[geometry-is-bottleneck]]) e le feature per-gaussiana non lo toccano.
- Costo: FPS 41→12, Time 40min→2h06.
- Conclusione: su bicycle i4 x2 il feature-splatting **non aiuta**. Prossimo passo pianificato:
  bicycle 4k con un sottoinsieme ridotto di F (vedi [[feature-splatting-stato]]).

## Feature apprese per-gaussiana — sweep F, bicycle 4k (x4 / x2 / x8) (28-30 set 2026)

Stessa leva (`--num_feats F`, `_feat` reso via `override_color`, geometria detached), su **bicycle a
piena risoluzione** (`images/` = 4946×3286, "4k"), `-r 1 --data_device cpu`, 30k, `--use_cnn_model
--cnn_arch cnn` (`cnn_model_v3`). Sweep con `test/feat_sweep.sh` (`PREFIX_OVERRIDE=bicycle_4k_x<S>`,
`EXTRA="-r 1 --data_device cpu"`, `FEATS="0 6 12 24"`). F e fattori scelti dall'utente. Δ = vs F=0
dello sweep; gap = TRAIN PSNR − TEST PSNR. CSV in `test/feat_sweep/bicycle_4k_x<S>_results.csv`.

NB metodologica: durante la notte 28→29 set due sweep x2 identici (vecchio driver scratchpad
sopravvissuto a `setsid` + nuovo chain) giravano **in parallelo sulla stessa GPU** scrivendo nelle
stesse cartelle → x2 corrotto e rilanciato pulito da solo il 29 set (i valori qui sono del run pulito).
La x2 è stata fermata a F=12 (f24 killato su richiesta per passare a x8). x4 e x8 complete (0/6/12/24).

### x4 (render W/4)
| F | TEST PSNR | TEST SSIM | TEST LPIPS | Δ PSNR | Δ SSIM | Δ LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time* | FPS* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 24.4400 | 0.7203 | 0.4032 | — | — | — | 24.5793 | 0.8001 | 0.3650 | 0.139 | 4.365.000 | 2:29:42 | 14.67 |
| 6 | 24.4246 | 0.7202 | 0.4012 | −0.0154 | −0.0001 | −0.0020 | 24.7200 | 0.8034 | 0.3610 | 0.295 | 4.380.451 | 3:20:41 | 9.87 |
| 12 | 24.4135 | 0.7196 | 0.3994 | −0.0265 | −0.0007 | −0.0038 | 24.7489 | 0.8056 | 0.3582 | 0.335 | 4.373.344 | 4:15:08 | 8.35 |
| 24 | 24.4272 | 0.7187 | 0.3989 | −0.0128 | −0.0016 | −0.0043 | 24.8145 | 0.8077 | 0.3558 | 0.387 | 4.386.166 | 5:24:26 | 5.84 |

### x2 (render W/2) — fermata a F=12
| F | TEST PSNR | TEST SSIM | TEST LPIPS | Δ PSNR | Δ SSIM | Δ LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time* | FPS* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 24.2895 | 0.7228 | 0.4202 | — | — | — | 24.0797 | 0.8024 | 0.3838 | −0.210 | 4.153.280 | 5:25:43 | 5.61 |
| 6 | 24.2974 | 0.7227 | 0.4210 | +0.0079 | −0.0001 | +0.0008 | 24.1026 | 0.8013 | 0.3848 | −0.195 | 4.131.921 | 7:24:06 | 4.13 |
| 12 | 24.2976 | 0.7226 | 0.4201 | +0.0081 | −0.0002 | −0.0001 | 24.1363 | 0.8026 | 0.3834 | −0.161 | 4.149.506 | 9:29:20 | 3.38 |

### x8 (render W/8)
| F | TEST PSNR | TEST SSIM | TEST LPIPS | Δ PSNR | Δ SSIM | Δ LPIPS | TRAIN PSNR | TRAIN SSIM | TRAIN LPIPS | gap | NG | Time* | FPS* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 23.7537 | 0.6656 | 0.4781 | — | — | — | 23.9759 | 0.7445 | 0.4286 | 0.222 | 3.365.794 | 1:30:28 | 26.40 |
| 6 | 23.8126 | 0.6717 | 0.4618 | +0.0589 | +0.0061 | −0.0163 | 24.4770 | 0.7644 | 0.4071 | 0.664 | 3.386.752 | 1:54:58 | 19.11 |
| 12 | 23.7931 | 0.6690 | 0.4630 | +0.0394 | +0.0034 | −0.0151 | 24.6514 | 0.7684 | 0.4059 | 0.858 | 3.378.246 | 2:16:43 | 14.92 |
| 24 | 23.7443 | 0.6676 | 0.4566 | −0.0094 | +0.0020 | −0.0215 | 24.9181 | 0.7790 | 0.3944 | 1.174 | 3.388.669 | 3:04:28 | 10.01 |

**\* Time e FPS per F>0 NON comparabili** (stesso caveat delle sezioni precedenti: prototipo a
ceil(F/3) passate del rasterizzatore a 3 canali, lower bound pessimista; solo F=0 è onesto).
PSNR/SSIM/LPIPS sono comparabili.

Gemelli CNN 4k F=0 di riferimento (già in questo file, sez. "Dataset 4k"): x2 24.2656/0.7222/0.4210,
x4 24.4273/0.7200/0.4036, x8 23.7854/0.6649/0.4780 — coincidono col nostro F=0 entro il rumore.

**Letture:**
- **Su bicycle 4k le feature NON aiutano**, a nessun fattore: x4 ΔPSNR sempre negativo; x2 piatto
  (+0.008 = rumore); x8 micro-segnale solo a F basso (F=6 +0.059) che poi **cala** (F=12 +0.039,
  F=24 −0.009). In tutti i casi il TRAIN sale monotòno e il gap cresce → capacità che finisce in
  **overfitting**, non in generalizzazione.
- Il piccolo segnale su x8 (render più degradato, W/8) è coerente con la nota "render degradato →
  guadagno apparente" ([[error-maps-render-vs-upscaler]]): più margine sul render debole, ma resta
  minuscolo e non tiene oltre F=6.
- Conferma trasversale di [[geometry-is-bottleneck]]: su bicycle il collo di bottiglia è la
  geometria/render, che le feature per-gaussiana (a colore costante sulla gaussiana) non toccano.
  Contrasto netto con bonsai (i4 x2 +0.68, i2 x4 +0.6), dove la geometria è buona. Vedi
  [[feature-splatting-stato]].

## Kernel fuso feature-splatting — FPS onesto, bonsai images_4 x2, F=9 (30 set 2026)

Fino ad ora Time/FPS del feature-splatting erano un "lower bound pessimista": il prototipo rende le
F feature in ⌈F/3⌉ passate del rasterizzatore a 3 canali (kernel non modificato). Qui si misura
l'FPS **vero** implementando il kernel a più canali. `NUM_CHANNELS` in `config.h` è compile-time e
vale per tutto il modulo; il path SH nativo funziona solo a 3 canali (guard `rasterizer_impl.cu`),
quindi ogni render passa per `colors_precomp` di larghezza `RASTER_CHANNELS` (RGB da SH in python) e
l'output viene affettato. Testate due varianti, entrambe su `cnn_model_v3`, 30k, geometria detached
in training come il prototipo (qualità A/B invariata); la fusione è applicata all'**eval** (no-grad):

- **2 passate** (`NUM_CHANNELS=9`): RGB (9ch) + feature (9ch) = 2 passate. `render_fused` non usata.
- **FUSA / 1 passata** (`NUM_CHANNELS=12`, `render_fused`): UNA sola rasterizzazione da 12 canali con
  RGB nei canali 0-2 e le 9 feature nei 3-11 → elimina sia la passata RGB sia quella feature.

| versione | passate render | TEST PSNR | SSIM | LPIPS | **FPS** | Time train |
|---|---|---|---|---|---|---|
| F=0 base (non-kernel, rif.) | 1 (RGB 3ch nativo) | 30.9327 | 0.9277 | 0.1716 | 102.83 | 16:28 |
| non-kernel F=9 (prototipo) | 1 RGB + ⌈9/3⌉=3 feat = 4 | 31.4629 | 0.9382 | 0.1541 | 49.74 | 30:02 |
| kernel "tutto a 9ch" F=9 (2 pass) | 2 | 31.4011 | 0.9390 | 0.1557 | 45.38 | 41:04 |
| **kernel FUSO F=9 (1 pass)** | **1** | 31.4363 | 0.9383 | 0.1567 | **60.51** | 42:17 |

**Letture:**
- **La passata fusa è la strada giusta: FPS 60.51 vs 49.74 del prototipo (+21.6%)**, a qualità
  identica (PSNR 31.44 vs 31.46 = rumore; SSIM/LPIPS pari). Elimina davvero le passate ridondanti.
- La variante intermedia "tutto a 9ch, 2 passate" **peggiora** (45.38): l'overhead di far passare
  anche l'RGB per il kernel a 9 canali (+ SH in python) mangia il risparmio delle passate feature.
  Solo fondendo RGB+feature in **una** passata il guadagno emerge.
- **Il costo onesto del feature-splatting F=9 è ~60.5 FPS** (non 49.74): il prototipo multi-passata
  sovrastimava il costo. In tesi il numero corretto al posto del lower-bound è **60.5** (base F=0 =
  102.83, quindi le feature restano un costo ma ~la metà, non 1/2 come sembrava).

**Caveat onesti:**
1. **Time di training NON migliora** (42:17 vs 30:02): il training usa ancora 2 passate a 12ch (RGB
   attached + feat detached, per preservare qualità/A-B). La fusione è solo all'eval/FPS (no-grad).
   Fondere anche il training richiederebbe il co-training (niente detach) → semantica diversa.
2. L'RGB nella passata fusa usa **SH in python**, non nativo. Con SH nativo nel kernel (modifica CUDA
   più profonda a `preprocess`) l'FPS salirebbe ancora: 60.5 è un guadagno reale ma non il tetto.

Setup: `RASTER_CHANNELS` (gaussian_renderer/__init__.py) deve combaciare con `NUM_CHANNELS` (config.h)
e serve `NUM_CHANNELS ≥ 3+F`. `render_fused` in train.py, usata in eval + misura FPS. Vedi
[[feature-splatting-stato]].

## Feature apprese per-gaussiana — SWEEP kernel FUSO (velocità reale), bonsai images_4 x2, 30k (30 set 2026)

Sweep completo F=0,3,6,9,12,18,24 con **kernel FUSO** (`NUM_CHANNELS=3+F`, RGB+feature in **una sola
passata** di rasterizzazione), ricompilato per ogni F. Stessa scena/config del prototipo multi-passata
(bonsai `images_4`, x2, 30k, `--use_cnn_model --cnn_arch cnn`, `cnn_model_v3`, `--num_feats F`). Log in
`test/kernel_test/bonsai_fused_f*`. Scopo: misurare il **costo onesto** (FPS) del feature-splatting,
non più il lower-bound pessimista del prototipo. Qualità = comparabile al proto; FPS = da confrontare.

| F | TEST PSNR | SSIM | LPIPS | TRAIN PSNR | NG | Time | FPS (fuso) | FPS (proto multi-pass) |
|---|---|---|---|---|---|---|---|---|
| 0 | 30.9760 | 0.9268 | 0.1710 | 32.1586 | 871.527 | 16:28 | 102.99 | 102.83 |
| 3 | 31.1441 | 0.9339 | 0.1614 | 32.7058 | 883.730 | 47:16 | 65.25 | 76.47 |
| 6 | 31.4994 | 0.9370 | 0.1582 | 32.9535 | 875.711 | 49:56 | 61.86 | 60.16 |
| 9 | 31.4317 | 0.9392 | 0.1553 | 33.1165 | 878.154 | 43:08 | 61.12 | 49.74 |
| 12 | 31.3585 | 0.9393 | 0.1561 | 33.2279 | 875.959 | 47:07 | 54.26 | 42.65 |
| 18 | 31.4769 | 0.9396 | 0.1544 | 33.3211 | 874.443 | 57:27 | 52.98 | 32.61 |
| 24 | 31.6377 | 0.9413 | 0.1507 | 33.3741 | 878.287 | 50:27 | 52.51 | 26.46 |

**Letture:**
- **Il kernel fuso appiattisce l'FPS** (~52–65 su tutto F≥3) mentre il prototipo multi-passata crollava
  linearmente (76→26). Al plateau di qualità (F=12–24) il fuso è **~2× più veloce**: F=24 52.51 vs
  26.46 (+98%), F=18 52.98 vs 32.61 (+62%), F=12 54.26 vs 42.65 (+27%).
- **Non torna al base** (F=0 102.99 → F≥3 ~52–65): resta un costo per-canale nel kernel singolo. A F
  basso (F=3) è persino un filo sotto il proto (65.25 vs 76.47): lì il proto era già 1 passata, il fuso
  a 6 canali non guadagna → dentro il rumore/NG diverso. Il guadagno del fuso emerge **solo a F alto**.
- **Qualità identica al proto entro il rumore** (F=24 fuso 31.6377 vs proto 31.6068; curva sovrapponibile,
  SSIM/LPIPS pari) → il kernel fuso è numericamente equivalente, cambia solo la velocità. F=9 fuso 61.12
  coerente col run singolo F=9 fuso precedente (60.51).
- **Time di training rumoroso e NON pulito** (43–57 min, F=18 outlier 57:27): il training usa ancora 2
  passate a `NUM_CHANNELS` (RGB attached + feat detached per l'A/B); la fusione è solo eval/FPS (no-grad).
  Usare l'**FPS (render puro)** come metrica di velocità onesta, non il Time.
- Per la tesi: il costo reale del feature-splatting al plateau è **~52 FPS** (F=24) contro il lower-bound
  pessimista di 26.46 del prototipo — il proto sovrastimava il costo di ~2×. Base F=0 = 103 FPS.

Setup: recompile per F (`compile_f*.log` in `test/kernel_test/`), `NUM_CHANNELS=3+F` in config.h +
`RASTER_CHANNELS` allineato. Vedi [[feature-splatting-stato]].


## Upscaler pre-addestrati (super-image) vs cnn_model_v3 — single_image.png, x2 (8 ott 2026)

Confronto di espressivita' su UNA immagine (`test/single_image.png`) a **x2**, stessa GT/LR per tutti.
GT ritagliata a dim. divisibili per scale: **820x1234** (la full e' 820x1235, larghezza dispari); LR =
`downscale(GT, area)` = **410x617**; baseline bicubica. I modelli `super-image` (repo `eugenesiow/`) sono
pre-addestrati -> **sola inferenza x2**. `cnn_model_v3` (`cnn_models/cnn_model_v3.py`,
`GaussianImplicitUpscaler`) non ha checkpoint -> **overfit** sull'immagine stessa (Adam lr 1e-4,
hidden_dim 64, 1500 it, nessuna geometria). LPIPS = lpipsPyTorch VGG, input `*2-1`. Script:
`test_pretrained_vs_cnn_v3.py`. GPU A40 (dopo ripristino driver).

| Metodo | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicubica (baseline) | 35.654 | 0.9532 | 0.0993 |
| Pan-BAM (eugenesiow/pan-bam) | 37.173 | 0.9644 | 0.1060 |
| EDSR-base (eugenesiow/edsr-base) | 37.136 | 0.9649 | 0.0982 |
| EDSR (eugenesiow/edsr) | 37.184 | 0.9649 | 0.0974 |
| **cnn_model_v3 (overfit 1500it, 0.18M)** | **38.711** | **0.9686** | **0.0789** |

**Letture:**
- `cnn_model_v3` batte i pre-addestrati su tutte e tre le metriche (PSNR 38.71 vs ~37.1-37.2). **Caveat
  d'onesta'**: cnn_model_v3 fa **overfit sulla stessa immagine** (train=eval) mentre i pre-addestrati
  fanno inferenza blind -> vantaggio strutturale, non confronto alla pari. Misura espressivita', non
  generalizzazione ne' utilita' nella pipeline 3DGS reale.
- I tre pre-addestrati sono equivalenti tra loro (~37.1-37.2 PSNR, SSIM 0.964-0.965); EDSR ed EDSR-base
  hanno LPIPS migliore di Pan-BAM (0.097-0.098 vs 0.106).
- **RCAN-BAM escluso**: il repo `eugenesiow/rcan-bam` ha SOLO `pytorch_model_4x.pt`, nessun peso 2x ->
  non testabile a x2 senza allenarlo.


## Upscaler pre-addestrati (super-image) vs cnn_model_v3 — single_image.png, x4 (8 ott 2026)

Stessa metodologia e script (`test_pretrained_vs_cnn_v3.py`) del test x2 sopra, su `test/single_image.png`
full-res (NON la versione /2). GT ritagliata a dim. divisibili per scale; LR = `downscale(GT, area)`;
pre-addestrati = sola inferenza; `cnn_model_v3` = overfit (Adam lr 1e-4, hidden_dim 64, 1500 it, no geometria).
LPIPS = lpipsPyTorch VGG, input `*2-1`. GPU A40.

### x4 — GT_crop 820x1232, LR 205x308
| Metodo | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicubica (baseline) | 28.394 | 0.7864 | 0.3236 |
| Pan-BAM (eugenesiow/pan-bam) | 28.827 | 0.8144 | 0.3381 |
| EDSR-base (eugenesiow/edsr-base) | 28.921 | 0.8180 | 0.3182 |
| RCAN-BAM (eugenesiow/rcan-bam) | 28.428 | 0.8001 | 0.3394 |
| EDSR (eugenesiow/edsr) | 28.393 | 0.8169 | 0.3090 |
| **cnn_model_v3 (overfit 1500it, 0.20M)** | **30.889** | **0.8325** | **0.2697** |

**Letture:**
- A **x4** stavolta RCAN-BAM e' incluso (il repo `eugenesiow/rcan-bam` ha il peso 4x). `cnn_model_v3`
  vince ancora e con margine piu' ampio (+1.97 PSNR sul miglior pretrained EDSR-base 30.889 vs 28.921);
  i quattro pre-addestrati sono raggruppati 28.4-28.9 PSNR, a tratti pari o sotto la bicubica
  (EDSR 28.393 ~ bicubica 28.394). LPIPS: EDSR migliore tra i pretrained (0.3090), Pan-BAM e RCAN-BAM
  peggio della bicubica.
- Vale sempre il caveat: `cnn_model_v3` fa **overfit sulla stessa immagine** (train=eval), i pre-addestrati
  fanno inferenza blind -> vantaggio strutturale. Il margine di cnn_v3 cresce dalla x2 (~+1.5 PSNR) alla
  x4 (~+2.0 PSNR).
- NB: il test x8 e' stato eseguito ma **NON salvato** qui su richiesta (a x8 nessun pretrained super-image
  esiste, repo `eugenesiow/` max 4x).


## Upscaler pre-addestrati vs cnn_model_v3 — PARTENDO da immagine gia' ridotta a /2, x2 e x4 (8 ott 2026)

Variante del confronto sopra: la GT di riferimento NON e' la full-res ma `single_image.png` **gia' dimezzata**
(area, 410x617), come se fosse nativa a meta' risoluzione (flag `--start_half` di `test_pretrained_vs_cnn_v3.py`).
Da quella: GT ritagliata a dim. divisibili per scale, LR = `downscale(GT, area)`, pre-addestrati = sola
inferenza, `cnn_model_v3` = overfit (Adam lr 1e-4, hidden_dim 64, 1500 it). LPIPS = lpipsPyTorch VGG, input
`*2-1`. GPU A40.

### start-da-/2, x2 — GT_crop 410x616, LR 205x308
| Metodo | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicubica (baseline) | 31.220 | 0.8979 | 0.1764 |
| Pan-BAM (eugenesiow/pan-bam) | 31.645 | 0.9125 | 0.1835 |
| EDSR-base (eugenesiow/edsr-base) | 31.703 | 0.9146 | 0.1731 |
| RCAN-BAM (eugenesiow/rcan-bam) | n.d. | n.d. | n.d. |
| EDSR (eugenesiow/edsr) | 31.540 | 0.9142 | 0.1682 |
| **cnn_model_v3 (overfit 1500it)** | **34.793** | **0.9304** | **0.1266** |

### start-da-/2, x4 — GT_crop 408x616, LR 102x154
| Metodo | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicubica (baseline) | 25.984 | 0.7135 | 0.3985 |
| Pan-BAM (eugenesiow/pan-bam) | 26.662 | 0.7497 | 0.4059 |
| EDSR-base (eugenesiow/edsr-base) | 26.754 | 0.7541 | 0.3841 |
| RCAN-BAM (eugenesiow/rcan-bam) | 26.543 | 0.7380 | 0.4093 |
| EDSR (eugenesiow/edsr) | 26.682 | 0.7549 | 0.3742 |
| **cnn_model_v3 (overfit 1500it)** | **29.723** | **0.8006** | **0.2784** |

**Letture:**
- Stesso quadro dei test full-res ma a metriche piu' basse (si parte da meta' risoluzione, meno dettaglio
  disponibile). `cnn_model_v3` vince ovunque: +3.09 PSNR a x2 (34.793 vs EDSR-base 31.703) e +2.97 a x4
  (29.723 vs EDSR-base 26.754).
- I pre-addestrati restano raggruppati di poco sopra la bicubica; a x2 Pan-BAM e' peggio della bicubica su
  LPIPS (0.1835 vs 0.1764). A x2 RCAN-BAM e' n.d. (nessun peso 2x); a x4 e' incluso (peso 4x).
- Solito caveat: `cnn_model_v3` fa overfit sull'immagine (train=eval), i pre-addestrati fanno inferenza blind.


## Upscaler pre-addestrati vs cnn_model_v3 — multi-vista, train/test separati (8 ott 2026)

Rifacimento LEGITTIMO dei confronti single-image delle sezioni precedenti (righe ~742-836), che
erano in overfit (train=eval) e quindi NON alla pari. Qui cnn_model_v3 si addestra SOLO sulle viste
di training e si valuta SOLO sulle viste di test held-out; i pre-addestrati fanno sola inferenza
sulle stesse viste di test. Stessi pesi/libreria (`super-image` 0.2.0, repo `eugenesiow/`: edsr,
edsr-base, pan-bam, rcan-bam), stessa LPIPS (lpipsPyTorch VGG, input `*2-1`), stessa split delle
sez. 5/8/9.

**Metodo comune.** Scena `bicycle`, `--eval` (llffhold=8) -> **169 viste train / 25 viste test**.
GT = `images_4` (full 822x1237 px). cnn_model_v3: hidden_dim 64, seed 0, **10000 iter**, Adam lr 1e-4,
nessun accesso alle viste di test in addestramento. Pre-addestrati: sola inferenza, nessun fine-tuning;
dove manca il peso per il fattore -> `n.d.`. Bicubica baseline sullo stesso ingresso. Metriche = **media
sulle 25 viste test**; per cnn_model_v3 si riporta anche il PSNR medio su 25 viste train e il tempo.
GPU A40, torch 2.4.0+cu121. Script e comandi:
- Test 1 (input pulito): `test/test2_multi_clean/multi_pretrained_vs_cnn_v3_clean.py`
  `python3 test/test2_multi_clean/multi_pretrained_vs_cnn_v3_clean.py -s ../../shared/nerf_real_360/bicycle --images images_4 --eval --scale_factor {2|4} --iterations 10000`
  LR = `downscale(GT)` pulito (area). **MOD-CROP**: GT ritagliata a dim. divisibili per scale (dichiarate
  nelle tabelle) -> scale esatta, niente deriva di griglia. (Per l'effetto mod-crop vs no-crop sulla
  bicubica vedi la sezione "Mod-crop vs no-crop" piu' sotto.)
- Test 2 (render frozen): `test/tools/multi_pretrained_vs_cnn_v3_frozen.py`
  `python3 test/tools/multi_pretrained_vs_cnn_v3_frozen.py -m test/render_sr_frozen/3dgs_lr -s ../../shared/nerf_real_360/bicycle --images images_4 --eval --load_iteration 30000 --scale_factor 2 --iterations 10000`
  LR = render della geometria FROZEN `test/render_sr_frozen/3dgs_lr` (SH3, iter_30000) a W/8; uscita images_4 (x2).
  Off-by-one px (render_LR 411x618 -> x2 = 822x1236 vs GT 822x1237): pred portata a dim. GT via bicubica.

### Test 1 — input pulito, x2 (GT_crop 822x1236 px, LR 411x618 px)
| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR (solo cnn) | Time (solo cnn) |
|---|---|---|---|---|---|
| bicubica (baseline) | 27.646 | 0.8226 | 0.2182 | — | — |
| cnn_model_v3 (0.18M) | 29.398 | 0.8668 | 0.1795 | 29.586 | 378s |
| Pan-BAM | 28.103 | 0.8576 | 0.2154 | — | — |
| EDSR-base | 28.178 | 0.8633 | 0.2022 | — | — |
| RCAN-BAM | n.d. | — | — | — | — |
| EDSR | 27.959 | 0.8622 | 0.1963 | — | — |

### Test 1 — input pulito, x4 (GT_crop 820x1236 px, LR 205x309 px)
| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR (solo cnn) | Time (solo cnn) |
|---|---|---|---|---|---|
| bicubica (baseline) | 23.765 | 0.5590 | 0.4433 | — | — |
| cnn_model_v3 (0.20M) | 24.607 | 0.6110 | 0.3951 | 24.034 | 74s |
| Pan-BAM | 24.048 | 0.6134 | 0.4333 | — | — |
| EDSR-base | 24.170 | 0.6228 | 0.4047 | — | — |
| RCAN-BAM | 23.941 | 0.5969 | 0.4320 | — | — |
| EDSR | 23.908 | 0.6240 | 0.3953 | — | — |

### Test 2 — render 3DGS frozen, x2 (GT 822x1237 px, render_LR 411x618 px)
| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR (solo cnn) | Time (solo cnn) |
|---|---|---|---|---|---|
| bicubica (baseline) | 24.096 | 0.6797 | 0.3239 | — | — |
| cnn_model_v3 (0.18M) | 24.526 | 0.7034 | 0.3005 | 25.304 | 221s |
| Pan-BAM | 24.376 | 0.7062 | 0.3117 | — | — |
| EDSR-base | 24.370 | 0.7073 | 0.3056 | — | — |
| RCAN-BAM | n.d. | — | — | — | — |
| EDSR | 24.373 | 0.7084 | 0.3030 | — | — |

**Controlli di coerenza.**
- Test 1 x2: cnn_model_v3 TEST PSNR = 29.398 vs **29.353** della sez. 5 (riga 100, stesso setup clean
  multi-vista) -> coerente (Delta +0.045; TRAIN 29.586 vs 29.582). NB: la bicubica qui e' 27.646 contro
  27.014 della sez. 5 (riga 91): piccola differenza (ritaglio GT a dim. pari + dettagli di eval), non
  tocca l'anchor richiesto (cnn_model_v3).
- Test 2 x2: cnn_model_v3 TEST = **24.526 / 0.7034 / 0.3005**, TRAIN 25.304 -> **identico** alla sez. 9
  (riga 161). Riproduzione esatta.

**Letture (misurato).**
- Con split train/test alla pari, cnn_model_v3 resta davanti in PSNR in tutti e tre i casi, ma il margine
  e' MOLTO piu' piccolo di quanto suggerivano i test single-image in overfit (li' era +1.5..+3 PSNR):
  Test 1 x2 +1.22 PSNR sul miglior pretrained (EDSR-base 28.178); Test 1 x4 +0.44 (EDSR-base 24.170);
  Test 2 x2 solo +0.15 (Pan-BAM 24.376).
- Su SSIM/LPIPS i pre-addestrati sono competitivi o migliori: a x4 EDSR ed EDSR-base battono cnn_model_v3
  in SSIM (0.6240/0.6228 vs 0.6110) e pareggiano in LPIPS (EDSR 0.3953 vs 0.3951); nel Test 2 i pretrained
  battono cnn_model_v3 in SSIM (EDSR 0.7084, EDSR-base 0.7073, Pan-BAM 0.7062 vs 0.7034) mentre cnn_model_v3
  tiene il miglior LPIPS (0.3005).
- RCAN-BAM: `n.d.` a x2 (nessun peso 2x nel repo), incluso a x4 (peso 4x) dove e' il pretrained piu' debole.

**Letture (interpretato).**
- Il confronto legittimo RIDIMENSIONA nettamente il vantaggio di cnn_model_v3: non e' un dominio schiacciante
  come nei test in overfit, ma un margine sottile e per lo piu' limitato al PSNR. cnn_model_v3 e'
  specializzato sulla scena (169 viste train), i pretrained sono generici e blind: che un modello specifico
  per-scena batta di cosi' poco modelli generici e' un risultato debole per cnn_model_v3.
- Il margine e' massimo con input pulito a x2 e quasi sparisce sul render frozen (Test 2: +0.15 sul miglior
  pretrained, +0.43 sulla bicubica). Coerente con la tesi della sez. 9: sul render 3DGS il collo di
  bottiglia e' l'informazione di geometria mancante, non l'upscaler -> tutti i metodi si accalcano a
  ~24.1-24.5 a prescindere dall'architettura. (Osservazione, non misura nuova.)


## Mod-crop vs no-crop: quanto del guadagno sulla bicubica è disallineamento di griglia (8 ott 2026)

**Motivazione.** `images_4` di bicycle è 1237x822: la **larghezza 1237 è dispari**. Con `--scale_factor 2`
la LR è 618 px (`1237//2`) e per tornare a 1237 serve un rapporto **1237/618 = 2.00162, NON intero** ->
la griglia bicubica va in **deriva subpixel** che penalizza la bicubica (e i pre-addestrati, che fanno x2
esatto). Un upsampler APPRESO (cnn_model_v3) può invece compensare la deriva in training/overfit. Lo
standard SR è il **mod-crop**: ritagliare la GT a dim. divisibili per la scala -> scala esatta, griglie
allineate. Qui quantifico quanta parte del vantaggio di cnn_model_v3 sulla bicubica era solo questo
artefatto. NB: non sovrascrive sez. 4/5, le affianca.

**Rasterizzatore 3DGS (verifica).** `gaussian_renderer/__init__.py`: `image_width = int(W/scale_factor)`
-> con W=1237, scale 2 rende a `int(618.5)=`**618** (x411), e sia il modulo (upscala a final_size=1237)
sia la bicubica di pipeline risalgono con lo **stesso rapporto non intero 2.0016**. Quindi il problema
vale identico nella pipeline 3DGS (sez. 2), non solo sull'input pulito.

### sez. 4 — overfit singola immagine, x2, 5000 it (bicubica e cnn_model_v3)
| Convenzione | bicubica PSNR | cnn_model_v3 PSNR | guadagno cnn−bic |
|---|---|---|---|
| no-crop (sez. 4 orig., GT 820x1235) | 33.770 | 39.719 | **5.949** |
| mod-crop (GT 820x1234) | 35.654 | 40.367 | **4.713** |

Il no-crop abbassa la bicubica di **1.884 dB** ma cnn_model_v3 di soli **0.648** -> ~**1.24 dB** del
vantaggio (il 21% del gain no-crop) era solo deriva di griglia assorbita dall'overfit, non qualità.

### sez. 5 — generalizzazione multi-vista, x2, 10k it (bicubica e cnn_model_v3)
| Convenzione | bicubica TEST PSNR | cnn_model_v3 TEST PSNR | guadagno cnn−bic |
|---|---|---|---|
| no-crop (= sez. 5 orig., riga 91/100) | 27.014 | 29.353 | **2.339** |
| mod-crop | 27.646 | 29.398 | **1.752** |

(Riproduzione esatta: no-crop ricalcolato = bicubica 27.014 / cnn 29.353, identico a sez. 5.) Il no-crop
abbassa la bicubica di **0.632** e cnn_model_v3 di soli **0.045** -> ~**0.59 dB** (il 25% del gain) era
disallineamento. Col confronto corretto (mod-crop) il margine di cnn_model_v3 sulla bicubica a x2 scende
da 2.34 a **1.75 dB**.

### Perché togliendo il crop la bicubica SCENDE ma i pre-addestrati (multi) SALGONO
Decomposizione misurata (stesso codice; single_image.png e media 8 viste test di bicycle):

| | bicubica no-crop − crop | EDSR no-crop − crop |
|---|---|---|
| singola immagine (LR larghezza 617, **dispari**) | **−1.88** | **−1.18** |
| multi-vista 8 viste (LR larghezza 618, **pari**) | **−0.60** | **+0.32** |

- **Bicubica:** scende SEMPRE col no-crop. Upscala direttamente 618->1237 col rapporto 2.0016 -> deriva di
  griglia pura, nessuna struttura che la compensi. La magnitudine dipende dal contenuto (il single_image è
  più ad alta frequenza -> −1.88; le foto bicycle più morbide -> −0.60).
- **Pre-addestrati:** fanno x2 ESATTO (618->1236, niente deriva interna). Il percorso no-crop ha allora DUE
  sotto-effetti opposti: (1) la LR presa dalla GT dispari è leggermente **shiftata** (area-pooling a stride
  non intero) -> disallinea l'uscita x2 dalla GT; (2) il **resize finale** 1236->1237 della pred rifà un
  upscale con lo stesso rapporto 2.0016 che **ri-stira e quasi cancella** lo shift di (1). Isolando i due
  (single): LR-dispari da sola 37.14->33.27, resize da solo 37.14->32.34, ma **insieme** risalgono a 35.95.
  Il netto è piccolo e **cambia segno** con le dimensioni/contenuto (single −1.18, multi +0.32): è un
  **artefatto di ricampionamento**, non una differenza di qualità.
- **Conclusione:** proprio perché bicubica e pre-addestrati reagiscono in modo incoerente (e sensibile alla
  parità) alla deriva, i numeri no-crop non sono confrontabili fra metodi. Il **mod-crop** elimina tutto
  (x2 esatto, niente resize, griglie allineate) ed è la convenzione adottata d'ora in poi per TUTTI i
  confronti (singola immagine e multi-vista, bicubica/pre-addestrati/cnn).

### Pipeline 3DGS (sez. 2) — bicubica da ricalcolare
Il rapporto non intero (618->1237) c'è identico nella pipeline. La bicubica di pipeline di sez. 2
(`Bicubica x2 pipeline` = 23.9766) è quindi penalizzata allo stesso modo. **La geometria 3DGS di quel run
(images_4 x2 30k, NG 3.401.323) NON è salvata in `outputs/`** -> per ricalcolarla con mod-crop sulle stesse
25 viste serve un re-training 30k (~28 min). DA FARE su conferma; valore mod-crop da riportare accanto a 23.9766.

## Costo di inferenza degli upscaler sul render frozen — x2 (8 ott 2026)

Completa il Test 2 della sezione «Upscaler pre-addestrati vs cnn_model_v3 — multi-vista» col **costo
computazionale**: sul render frozen la qualità dei metodi è quasi identica (cnn_model_v3 24.526,
EDSR 24.373), quindi ciò che li distingue è quanto costano per frame.

**Metodo (misurato).** Script `test/tools/time_upscalers_frozen.py` (riusa la macchina di
`render_upscaler.py`: stessi render LR frozen + GT del Test 2, stesse 25 viste test, geometria
`test/render_sr_frozen/3dgs_lr` SH3 iter_30000). Comando:
`python3 test/tools/time_upscalers_frozen.py -m test/render_sr_frozen/3dgs_lr -s .../bicycle --images images_4 --eval --load_iteration 30000 --scale_factor 2`.
Protocollo di cronometraggio = la prassi FPS del progetto (`train.py:954-980`): `model.eval()`,
`torch.no_grad()`, **fp32, batch 1**; ingressi (render LR 411×618) **già su GPU** prima del
cronometro; **10 passate di warm-up scartate**; cronometro con `torch.cuda.Event` + `synchronize()`
prima e dopo ogni chiamata; **ogni vista ripetuta 5 volte → mediana per vista**, poi media e
deviazione standard sulle 25 viste. Misurato il **solo forward dell'upscaler** (escluso render 3DGS,
caricamento da disco, conversione PIL/numpy per super-image, calcolo metriche). Memoria di picco =
`torch.cuda.max_memory_allocated`, azzerata (`reset_peak_memory_stats`) prima di ogni metodo. cnn_model_v3
costruito con la stessa architettura del Test 2 (hidden_dim 64, 0.18M): i **tempi** non dipendono dai pesi,
quindi nessun nuovo addestramento. Il **render 3DGS a LR** (411×618) misurato una volta sulle stesse 25 viste
con lo stesso protocollo. **Ambiente:** GPU NVIDIA A40, driver 535.216.01, CUDA 12.1, torch 2.4.0+cu121,
nessun altro processo attivo sulla GPU durante la misura. FPS = 1000 / (ms render + ms upscaler).

**Render 3DGS a LR (411×618) = 15.828 ± 0.500 ms/frame** (mem. picco 5467 MB), uguale per tutti.

| Metodo | Param. (M) | Upscaler ms/frame (media ± dev) | Render ms/frame | Totale ms | FPS | Mem. picco (MB) | TEST PSNR |
|---|---|---|---|---|---|---|---|
| bicubica | 0.00 | 0.143 ± 0.001 | 15.828 | 15.970 | 62.62 | 4181 | 24.096 |
| cnn_model_v3 | 0.18 | 8.136 ± 0.026 | 15.828 | 23.964 | 41.73 | 4483 | 24.526 |
| EDSR-base | 1.37 | 50.864 ± 0.086 | 15.828 | 66.691 | 14.99 | 4783 | 24.370 |
| Pan-BAM | 0.26 | 38.218 ± 0.071 | 15.828 | 54.045 | 18.50 | 4484 | 24.373† |
| EDSR | 40.73 | 587.877 ± 2.860 | 15.828 | 603.704 | 1.66 | 6822 | 24.373 |

PSNR ricopiato dal Test 2 (sezione multi-vista). † Pan-BAM TEST PSNR = 24.376 (nel Test 2); qui in
colonna è riportato per confronto di costo, la qualità resta quella del Test 2.

**Letture (misurato).**
- **cnn_model_v3 è l'unico upscaler con rete che sta a FPS di rendering interattivo: 41.7 FPS**
  (8.1 ms/frame), ~metà del costo-frame della bicubica pura a valle del render (il render da solo è
  62.6 FPS). Con soli **0.18M di parametri** è il più leggero dopo la bicubica.
- **I pre-addestrati pagano molto di più a parità di qualità.** Pan-BAM (0.26M) costa 38.2 ms
  (18.5 FPS), EDSR-base (1.37M) 50.9 ms (15.0 FPS): 4.7–6.3× il forward di cnn_model_v3, pur avendo
  TEST PSNR ~0.15 dB **sotto**. EDSR (40.73M) è fuori scala: **588 ms/frame → 1.66 FPS**, 72× cnn_model_v3,
  per lo stesso PSNR di 24.37.
- **Memoria.** cnn_model_v3 e Pan-BAM stanno entro ~4.5 GB di picco (vicino alla bicubica, 4.2 GB);
  EDSR-base 4.8 GB; EDSR arriva a 6.8 GB. Il render 3DGS da solo tocca 5.5 GB (passata di rasterizzazione).

**Letture (interpretato).**
- Il costo degli upscaler SR classici **non è giustificato** su questo punto operativo: spendono 5–72×
  il tempo di cnn_model_v3 per una qualità pari o leggermente inferiore. cnn_model_v3 è piccolo e
  specializzato sul render (dominio visto in training), i pre-addestrati sono reti generaliste e pesanti
  tarate sul pulito.
- Il forward di cnn_model_v3 (8.1 ms) è ~la metà del render 3DGS (15.8 ms): sul totale pesa ~34%, quindi
  l'upscaler **non è il collo di bottiglia** della pipeline — lo è il rasterizzatore. Resta un margine
  per rendering interattivo (>40 FPS). I tempi super-image **sì**: EDSR dominerebbe il totale (97%).
- I numeri di param./memoria/tempo di EDSR vanno letti come "tetto alto" dell'SR classico pesante; il
  punto per la tesi è che un modulo da 0.18M allenato sul render batte in costo **e** in qualità reti
  fino a ~40M di parametri pre-addestrate sul pulito.


## Confronto 2D upscaler pre-addestrati vs cnn_model_v3 — bonsai (8 ott 2026)

Ripetizione su **bonsai** dei due confronti già fatti su bicycle (sez. "multi-vista, train/test
separati" riga ~838 e "Costo di inferenza sul render frozen" riga ~987), con lo **stesso codice e
protocollo**: stessi script, stessa libreria (`super-image` 0.2.0, repo `eugenesiow/`: edsr,
edsr-base, pan-bam, rcan-bam), stessa LPIPS (lpipsPyTorch VGG, input `*2-1`), stessa split LLFF
(llffhold=8). cnn_model_v3: hidden_dim 64, seed 0, **10000 iter**, Adam lr 1e-4, loss MSE; nessun
accesso alle viste di test in addestramento. GPU A40, torch 2.4.0+cu121.

**Dati scena.** `bonsai`, `--eval` -> **255 viste train / 37 viste test**. GT = `images_4`
(520x780 px). Mod-crop: dimensioni già divisibili per 2 e 4, quindi GT_crop = 520x780 invariata.
Comandi:
- Test 1 (input reale/pulito): `test/test2_multi_clean/multi_pretrained_vs_cnn_v3_clean.py`
  `... -s ../../shared/nerf_real_360/bonsai --images images_4 --eval --scale_factor {2|4} --iterations 10000`
  LR = `downscale(GT)` pulito (area), MOD-CROP.
- Test 2 (render frozen): geometria 3DGS ottimizzata su `images_8` per 30000 iter e congelata
  (`test/render_sr_frozen_bonsai/3dgs_lr`, SH3, iter_30000, ~893k gaussiane); render a W/8 (260x390),
  uscita images_4 (520x780) -> x2.
  `test/tools/multi_pretrained_vs_cnn_v3_frozen.py -m test/render_sr_frozen_bonsai/3dgs_lr -s ../../shared/nerf_real_360/bonsai --images images_4 --eval --load_iteration 30000 --scale_factor 2 --iterations 10000`

### Test 1 — ingresso reale, x2 (GT_crop 520x780 px, LR 260x390 px)
| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR (solo cnn) | Time (solo cnn) |
|---|---|---|---|---|---|
| bicubica (baseline) | 33.480 | 0.9396 | 0.1370 | — | — |
| cnn_model_v3 (0.18M) | 35.489 | 0.9595 | 0.0949 | 35.506 | 92s |
| Pan-BAM | 34.246 | 0.9528 | 0.1044 | — | — |
| EDSR-base | 34.191 | 0.9528 | 0.1033 | — | — |
| RCAN-BAM | n.d. | — | — | — | — |
| EDSR | 34.341 | 0.9547 | 0.0995 | — | — |

### Test 1 — ingresso reale, x4 (GT_crop 520x780 px, LR 130x195 px)
| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR (solo cnn) | Time (solo cnn) |
|---|---|---|---|---|---|
| bicubica (baseline) | 27.905 | 0.7871 | 0.3371 | — | — |
| cnn_model_v3 (0.20M) | 29.045 | 0.8274 | 0.2810 | 29.002 | 47s |
| Pan-BAM | 28.329 | 0.8230 | 0.2914 | — | — |
| EDSR-base | 28.425 | 0.8254 | 0.2795 | — | — |
| RCAN-BAM | 28.117 | 0.7936 | 0.3233 | — | — |
| EDSR | 28.232 | 0.8241 | 0.2771 | — | — |

### Test 2 — render 3DGS frozen, x2 (GT 520x780 px, render_LR 260x390 px)
| Metodo | TEST PSNR | TEST SSIM | TEST LPIPS | TRAIN PSNR (solo cnn) | Time (solo cnn) |
|---|---|---|---|---|---|
| bicubica (baseline) | 30.093 | 0.9073 | 0.2116 | — | — |
| cnn_model_v3 (0.18M) | 30.891 | 0.9248 | 0.1792 | 31.807 | 151s |
| Pan-BAM | 30.552 | 0.9223 | 0.1859 | — | — |
| EDSR-base | 30.546 | 0.9226 | 0.1854 | — | — |
| RCAN-BAM | n.d. | — | — | — | — |
| EDSR | 30.631 | 0.9246 | 0.1825 | — | — |

### Test 2 — costo di inferenza sul render frozen, x2 (37 viste test)
Protocollo FPS identico a bicycle (warm-up 10, 5 passate -> mediana per vista, media±dev sulle 37 viste;
solo forward upscaler; `max_memory_allocated` azzerata per metodo). GPU A40, torch 2.4.0+cu121.
**Render 3DGS a LR (260x390) = 9.695 ± 2.680 ms/frame** (mem. picco 2469 MB), uguale per tutti.
FPS = 1000 / (ms render + ms upscaler). RCAN-BAM escluso (nessun peso 2x). Comando:
`test/tools/time_upscalers_frozen.py -m test/render_sr_frozen_bonsai/3dgs_lr -s ../../shared/nerf_real_360/bonsai --images images_4 --eval --load_iteration 30000 --scale_factor 2`

| Metodo | Param. (M) | Upscaler ms/frame (media ± dev) | Render ms/frame | Totale ms | FPS | Mem. picco (MB) | TEST PSNR |
|---|---|---|---|---|---|---|---|
| bicubica | 0.00 | 0.049 ± 0.004 | 9.695 | 9.744 | 102.63 | 2161 | 30.093 |
| cnn_model_v3 | 0.18 | 5.142 ± 0.804 | 9.695 | 14.837 | 67.40 | 2283 | 30.891 |
| Pan-BAM | 0.26 | 22.398 ± 4.591 | 9.695 | 32.093 | 31.16 | 2283 | 30.552 |
| EDSR-base | 1.37 | 36.434 ± 4.618 | 9.695 | 46.129 | 21.68 | 2407 | 30.546 |
| EDSR | 40.73 | 363.669 ± 46.277 | 9.695 | 373.364 | 2.68 | 3311 | 30.631 |

**Letture (misurato).**
- Come su bicycle, cnn_model_v3 resta davanti in PSNR in tutti e tre i casi: Test 1 x2 +1.15 sul miglior
  pretrained (EDSR 34.341); Test 1 x4 +0.62 (EDSR-base 28.425); Test 2 x2 +0.26 (EDSR 30.631). Su bonsai
  tiene anche il miglior SSIM e LPIPS in Test 1 x2 e Test 2 x2; a x4 EDSR/EDSR-base pareggiano/battono su
  SSIM-LPIPS (EDSR LPIPS 0.2771 vs 0.2810) come su bicycle.
- Il margine si assottiglia passando da ingresso reale a render frozen (+1.15 -> +0.26 sul miglior
  pretrained), stesso andamento di bicycle: sul render il collo di bottiglia è la geometria, non l'upscaler.
- Costo: cnn_model_v3 (0.18M) è l'unico upscaler con rete a FPS interattivi (67.4 FPS, 5.1 ms); Pan-BAM
  (0.26M) 31 FPS, EDSR-base (1.37M) 22 FPS, EDSR (40.73M) 2.7 FPS — 4.4–71× il forward di cnn_model_v3 per
  qualità pari o inferiore. Coerente con bicycle.

---

## Ablazione detach × loss (UNITO-Tesi) — bonsai images_4 x2, 30k

Esperimenti su **UNITO-Tesi** (codice ripulito). Metriche allineate a questo repo: PSNR/SSIM = funzioni 3DGS (ssim finestra gaussiana 11), **LPIPS = lpipsPyTorch VGG con ingressi *2-1**; FPS = warm-up 3 + 100 render forward sul test (incl. upscaler). Modello upscaler = `cnn_model_v3`. Valori verificati dai log (`UNITO-Tesi/experiments/optionA/RESULTS.md` e `RESULTS_detach.md`).

- **detach**: primitive = L1+D-SSIM low-res; upscaler = loss full-res su render DETACHED (gradiente NON risale alle gaussiane).
- **no-detach** (Opzione A): loss UNICA full-res end-to-end (gradiente risale anche alle gaussiane).

| modo | loss upscaler/unica | PSNR | SSIM | LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|
| detach    | MSE    | 30.9037 | 0.9257 | 0.1773 | 881.956 | 15:36 | 113.54 |
| detach    | D-SSIM | 31.0587 | 0.9313 | 0.1718 | 876.100 | 16:58 | 113.67 |
| no-detach | MSE    | 29.3012 | 0.8617 | 0.3163 | 140.831 | 09:22 | 178.68 |
| no-detach | D-SSIM | 31.5254 | 0.9394 | 0.1651 | 792.630 | 15:20 | 124.80 |
| no-detach | L1     | 30.9562 | 0.9199 | 0.2081 | 407.680 | 10:52 | 156.75 |

Riferimento: detach+MSE riproduce il 3dgs-original CNN x2 (30.96 / 0.9268 / 0.171).

**Letture (misurato, bonsai, singolo seed).**
- Con **MSE** il detach è essenziale: no-detach+MSE collassa (NG 141k, PSNR 29.30) — gradiente MSE piatto, densify affamata.
- Con **D-SSIM** il no-detach supera di poco il detach (31.53 vs 31.06 PSNR, SSIM/LPIPS concordi) con meno gaussiane (793k vs 876k) e più FPS (125 vs 114).
- La leva dominante è la **loss** (D-SSIM >> MSE), non il detach. Config migliore: **no-detach + D-SSIM**.
- Da confermare su almeno una seconda scena (sorpasso no-detach vs detach con D-SSIM = +0.5 dB, possibile rumore).

---

## Ablazione detach × loss (UNITO-Tesi) — bicycle images_4 x2, 30k

Replica su bicycle della stessa ablazione fatta su bonsai (stesso codice/metriche: PSNR/SSIM 3DGS, LPIPS lpipsPyTorch *2-1, FPS warm-up3+100, modello `cnn_model_v3`). Valori verificati dai log (`UNITO-Tesi/experiments/optionA_bicycle/RESULTS_bicycle.md`).

| modo | loss upscaler/unica | PSNR | SSIM | LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|
| detach    | MSE    | 24.5294 | 0.6977 | 0.3032 | 3.392.297 | 38:58 | 44.17 |
| detach    | D-SSIM | 24.3278 | 0.7056 | 0.2987 | 3.341.575 | 42:03 | 44.34 |
| no-detach | MSE    | 22.8986 | 0.4950 | 0.5537 |   161.288 | 15:28 | 106.52 |
| no-detach | D-SSIM | 23.8611 | 0.6706 | 0.3399 | 2.924.252 | 36:56 | 49.42 |
| no-detach | L1     | 23.5033 | 0.5504 | 0.4965 |   588.593 | 18:57 | 88.46 |

Riferimento: 3dgs-original CNN x2 (bicycle) = 24.46 / 0.6948 / 0.2968 — riprodotto da detach+MSE (24.53).

**Letture (misurato, bicycle, singolo seed) — RIBALTONE rispetto a bonsai.**
- Su bicycle (scena difficile) **vince il detach**: detach+MSE 24.53 PSNR (migliore), detach+DSSIM miglior SSIM/LPIPS (0.7056 / 0.2987). Entrambi i detach ~= riferimento.
- Il **no-detach perde**: no-detach+DSSIM 23.86 (−0.67 dB vs detach+MSE), e **instabile** (PSNR sale a 15k 24.01 poi cala a 30k 23.86, mentre il detach sale monotòno). no-detach+MSE collassa (NG 161k, 22.90), come su bonsai.
- **Conclusione cross-scena**: il vantaggio del no-detach+DSSIM su bonsai era scena-dipendente (scena facile). Su scene ricche di dettaglio il **detach è più robusto e stabile** ed è quello allineato al riferimento. La loss resta la leva dominante (D-SSIM >> MSE in no-detach); scelta robusta complessiva = **detach**.

---

## Opzione A — detach vs no-detach, campagna completa 9 scene (UNITO-Tesi, 2026-10-13)

Estensione delle 2×2 bonsai/bicycle a tutte e 9 le scene Mip-NeRF360. Confronto a parità di loss
**no-detach+D-SSIM vs detach+D-SSIM**, x2 (images_4) e x4 (images_2), 30k, `cnn_model_v3`,
metriche solite. Singolo seed. Dettagli: `UNITO-Tesi/knowledge/experiments-optionA-detach-vs-nodetach.md`.

| scena | ND PSNR x2 | DET PSNR x2 | Δ x2 | NG(det x2) | vince |
|---|---|---|---|---|---|
| counter  | 28.78 | 28.36 | +0.41 |   564.956 | no-detach |
| room     | 32.34 | 31.03 | +1.30 |   661.625 | no-detach |
| bonsai   | 31.53 | 31.06 | +0.47 |   876.100 | no-detach |
| kitchen  | 30.26 | 29.37 | +0.89 | 1.063.427 | no-detach |
| garden   | 26.12 | 25.86 | +0.26 | 1.954.876 | no-detach |
| flowers  | 20.51 | 21.33 | -0.81 | 2.154.326 | detach |
| treehill | 21.90 | 22.25 | -0.34 | 2.705.645 | detach |
| stump    | 25.25 | 26.14 | -0.90 | 3.257.347 | detach |
| bicycle  | 23.86 | 24.33 | -0.47 | 3.341.575 | detach |

**Conclusione.** Il vincitore separa **9/9** sul numero di gaussiane (gap pulito 1.95M → 2.15M):
geometria buona (NG < ~2M, indoor + garden) → **no-detach** vince (fino a +1.3 dB, spesso con meno
gaussiane); geometria difficile (NG > ~2M, vegetazione/outdoor unbounded) → **detach** vince ed è
più stabile. A x4 il vincitore per scena è identico. Il PSNR NON è un buon predittore (stump: PSNR
~26 ma vince il detach); il #gaussiane sì. Supera/precisa il vecchio RULED-OUT
"render-grad-to-gaussians" (valido solo sulle scene difficili).

## Baseline analitiche pure — nearest + Lanczos, 9 scene Mip-NeRF360 (UNITO-Tesi, 2026-10-14)

Baseline "pure" della famiglia non-appresa: nessuna CNN, le gaussiane si allenano solo a bassa
risoluzione e in eval il render viene **upscalato analiticamente** (flag `--upscale {nearest,lanczos}`
in `train.py`). Completano le baseline bicubica/CNN già in tabella con i due estremi: nearest (box) e
Lanczos. x2 (images_4) / x4 (images_2), 30k, viste TEST, metriche solite (PSNR/SSIM 3DGS, LPIPS
lpipsPyTorch *2-1, FPS warm-up3+100). Valori FINALI @30000. Dati completi anche @7k/15k in
`UNITO-Tesi/experiments/baseline_analytic/RESULTS_baselines.md`.

### x2 (images_4)

| scena | metodo | TEST PSNR | TEST SSIM | TEST LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|
| bicycle  | nearest | 23.2622 | 0.6218 | 0.4628 | 3.343.061 | 27:26 | 69.75 |
| bicycle  | lanczos | 24.0133 | 0.6624 | 0.3263 | 3.342.532 | 27:22 | 19.88 |
| bonsai   | nearest | 28.4769 | 0.8741 | 0.3027 |   875.107 | 10:56 | 193.61 |
| bonsai   | lanczos | 30.2454 | 0.9106 | 0.1917 |   872.130 | 11:08 | 27.91 |
| counter  | nearest | 26.2026 | 0.7995 | 0.3563 |   567.045 | 09:12 | 234.62 |
| counter  | lanczos | 27.4711 | 0.8404 | 0.2484 |   563.504 | 09:06 | 51.28 |
| flowers  | nearest | 21.0448 | 0.5373 | 0.4990 | 2.199.777 | 19:34 | 111.21 |
| flowers  | lanczos | 21.4174 | 0.5666 | 0.4118 | 2.171.462 | 19:32 | 22.98 |
| garden   | nearest | 24.4569 | 0.6721 | 0.4077 | 1.959.470 | 19:38 | 108.67 |
| garden   | lanczos | 25.3653 | 0.7166 | 0.2783 | 1.953.508 | 19:38 | 24.50 |
| kitchen  | nearest | 26.4586 | 0.7624 | 0.3285 | 1.066.194 | 14:09 | 128.57 |
| kitchen  | lanczos | 27.9870 | 0.8063 | 0.2312 | 1.064.700 | 14:14 | 28.62 |
| room     | nearest | 28.2571 | 0.8557 | 0.3342 |   677.937 | 08:49 | 275.50 |
| room     | lanczos | 29.8753 | 0.8883 | 0.2570 |   660.519 | 08:58 | 27.16 |
| stump    | nearest | 25.0004 | 0.6459 | 0.5262 | 3.267.444 | 24:32 | 86.90 |
| stump    | lanczos | 25.9802 | 0.7051 | 0.3166 | 3.269.822 | 25:08 | 16.08 |
| treehill | nearest | 22.3201 | 0.5559 | 0.5171 | 2.677.417 | 22:34 | 92.12 |
| treehill | lanczos | 22.5827 | 0.5828 | 0.4287 | 2.654.222 | 22:34 | 21.96 |

### x4 (images_2)

| scena | metodo | TEST PSNR | TEST SSIM | TEST LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|
| bicycle  | nearest | 22.2602 | 0.4992 | 0.6108 | 2.578.403 | 21:15 | 87.10 |
| bicycle  | lanczos | 22.9322 | 0.5427 | 0.4550 | 2.575.463 | 21:24 | 18.96 |
| bonsai   | nearest | 27.5608 | 0.8108 | 0.4991 |   815.593 | 10:41 | 210.89 |
| bonsai   | lanczos | 29.3380 | 0.8685 | 0.3273 |   818.279 | 10:53 | 21.61 |
| counter  | nearest | 26.2452 | 0.7775 | 0.4969 |   618.039 | 09:57 | 207.03 |
| counter  | lanczos | 27.3630 | 0.8251 | 0.3648 |   617.560 | 10:05 | 23.41 |
| flowers  | nearest | 20.2098 | 0.4199 | 0.6207 | 1.514.491 | 14:16 | 149.58 |
| flowers  | lanczos | 20.8221 | 0.4680 | 0.4983 | 1.507.284 | 14:23 | 22.75 |
| garden   | nearest | 23.3298 | 0.5322 | 0.5771 | 1.383.520 | 14:29 | 133.69 |
| garden   | lanczos | 24.0174 | 0.5719 | 0.4221 | 1.386.063 | 14:45 | 22.98 |
| kitchen  | nearest | 25.8615 | 0.6904 | 0.4852 |   963.000 | 13:03 | 153.93 |
| kitchen  | lanczos | 27.2848 | 0.7531 | 0.3329 |   958.954 | 13:20 | 16.03 |
| room     | nearest | 28.3249 | 0.8273 | 0.4710 |   685.558 | 09:16 | 270.41 |
| room     | lanczos | 29.4797 | 0.8604 | 0.3764 |   685.151 | 09:26 | 22.52 |
| stump    | nearest | 24.5205 | 0.5788 | 0.6211 | 2.813.263 | 21:21 | 94.72 |
| stump    | lanczos | 25.3060 | 0.6404 | 0.4150 | 2.846.420 | 21:22 | 19.33 |
| treehill | nearest | 21.9585 | 0.4919 | 0.6398 | 2.090.056 | 17:13 | 119.52 |
| treehill | lanczos | 22.4185 | 0.5230 | 0.5302 | 2.114.051 | 17:43 | 22.46 |

**Lettura.** Lanczos batte nearest su tutte le scene e metriche, con il salto più grande su LPIPS
(fino a −0.14). Lanczos ≈ bicubica (vista nelle tabelle precedenti), nearest è l'estremo inferiore.
Costo: l'upscale Lanczos è CPU-only (round-trip PIL) → FPS molto più bassi (~16–60 vs ~85–290 di
nearest), ma qualità-neutro rispetto al metodo (non cambia i PSNR/SSIM/LPIPS). Gerarchia complessiva
confermata: nearest < bicubica ≈ Lanczos < CNN < 3DGS nativo.

## TODO 1A — SRCNN frozen come base vs bicubica — bicycle + bonsai (UNITO-Tesi, 2026-10-13)

Test: una **SRCNN frozen** come *base* dell'upscale residuo (output = base + residuo CNN) batte la
base bicubica di default? bicycle + bonsai, x2 (images_4) / x4 (images_2), 30k, `cnn_model_v3`, rami
{no-detach+D-SSIM, detach+L2}. 8 run base=srcnn + 2 run base=bicubic (no-detach+D-SSIM x4, riferimento
mancante girato apposta). Metriche solite, valori FINALI @30000. Completo @7k/15k in
`UNITO-Tesi/experiments/srcnn_base/RESULTS_srcnn.md`.

| scena | scala | base | ramo | TEST PSNR | TEST SSIM | TEST LPIPS | NG | Time | FPS |
|---|---|---|---|---|---|---|---|---|---|
| bicycle | x2 | srcnn | no-detach+D-SSIM | 23.9457 | 0.6814 | 0.3244 | 3.203.348 | 52:01 | 27.91 |
| bicycle | x2 | srcnn | detach+L2 | 24.4571 | 0.6954 | 0.3027 | 3.388.770 | 45:58 | 27.20 |
| bicycle | x4 | srcnn | no-detach+D-SSIM | 22.9541 | 0.5769 | 0.4501 | 1.930.587 | 47:13 | 27.54 |
| bicycle | x4 | srcnn | detach+L2 | 23.3595 | 0.5758 | 0.4251 | 2.563.656 | 38:19 | 25.73 |
| bonsai | x2 | srcnn | no-detach+D-SSIM | 31.5853 | 0.9396 | 0.1625 | 870.577 | 21:03 | 71.62 |
| bonsai | x2 | srcnn | detach+L2 | 30.8737 | 0.9239 | 0.1764 | 872.407 | 18:08 | 70.27 |
| bonsai | x4 | srcnn | no-detach+D-SSIM | 30.6743 | 0.9126 | 0.3024 | 771.824 | 40:11 | 32.02 |
| bonsai | x4 | srcnn | detach+L2 | 30.0646 | 0.8893 | 0.3189 | 816.311 | 27:25 | 31.79 |
| bicycle | x4 | bicubic | no-detach+D-SSIM | 22.8940 | 0.5707 | 0.4599 | 1.873.428 | 25:21 | 82.68 |
| bonsai | x4 | bicubic | no-detach+D-SSIM | 30.6196 | 0.9121 | 0.3051 | 727.687 | 20:34 | 120.78 |

**Lettura.** La **SRCNN frozen come base ≈ bicubica**: sul confronto diretto no-detach+D-SSIM x4 il
divario è +0.06 dB (bicycle 22.95 vs 22.89) / +0.05 dB (bonsai 30.67 vs 30.62), dentro il rumore, con
SSIM/LPIPS praticamente pari (e la SRCNN costa parecchi FPS in più: ~27 vs ~83 su bicycle, per il
forward della rete base). La SRCNN **non porta vantaggio** come base pre-upscale. I riferimenti bicubica
x2 no-detach+D-SSIM stanno nelle tabelle Opzione A (bicycle 23.86, bonsai 31.53): stessa conclusione.
