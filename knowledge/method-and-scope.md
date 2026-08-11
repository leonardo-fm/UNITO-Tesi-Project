# Metodo da rispettare

Cambiare **una variabile sola** per test, e misurare **sempre** il baseline banale (bicubic sullo
stesso identico input) accanto al modello. Senza quel confronto i numeri assoluti non dicono
nulla — è così che è emerso che la CNN era quasi un no-op nella pipeline.

Attenzione ai confronti non validi: `evaluate_dataset_on_gt` dà alla CNN `downscale(gt_image)`,
cioè la ground truth della vista stessa. È un **oracolo / upper bound**, non novel-view
synthesis: non va messo in tabella accanto al 3DGS.

## Fuori scope

- `scene/`, `gaussian_renderer/`, `arguments/`, `submodules/` — near-identici a upstream 3DGS,
  fuori scope salvo indicazione contraria.
- `autoencoder/` — legacy (`cnn_model*.py`, `model.py`, `test*_upscale.py`, `check.py`,
  `compare_metrics.py`, `main.py`, `resize*.py`). Il suo `test_images/` è ancora usato come
  sorgente di immagini di test.
- `cnn_test.py` — harness single-image standalone (train + eval di un upscaler su una sola
  immagine, disaccoppiato dalle Gaussiane). Utile come banco isolato; **ha ancora il bug LPIPS**
  (`normalize` mancante).
- `cnn_test_2.py`, `cnn_models/learnable_downsampler.py` — artefatti dell'esperimento
  LearnableDownsampler, ruled out.

## Nota legale

La licenza (`LICENSE.md`, Inria/MPII) è non-commerciale, solo ricerca — segnalarlo prima di
suggerire qualunque riuso commerciale.
