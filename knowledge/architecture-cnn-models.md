# `cnn_models/`

Tutte le varianti condividono il nome classe `GaussianImplicitUpscaler` e la firma
`forward(x_lr) -> dict` con chiave `"image"`, quindi sono **intercambiabili cambiando una riga di
import**.

Template comune (tutte tranne `cnn_model_full.py`), costruito dentro `forward()` dal solo `x_lr`:
side-channel concatenati alla RGB LR (mappa di edge stile Sobel, mappa di errore
`x_lr - down↓up`, griglia di coordinate); `ResBlock` = due conv 3x3 + LeakyReLU(0.2) con
residuo; **ricostruzione residuale su base bicubica** (l'uscita del PixelShuffle si *somma* a
`bicubic(x_lr)`, con l'ultima conv a zero-init → la rete parte come no-op e impara solo il
residuo). Il corpo lavora tutto a risoluzione LR: solo il PixelShuffle finale porta a piena
risoluzione (da cui il modello di costo in
[experiments-lowres-training](experiments-lowres-training.md)).

| File | Cosa aggiunge |
|---|---|
| `cnn_model_v1.py` | **BASE** — 11 canali di input, 2 ResBlock standard |
| `cnn_model_v1_PE.py` | **+PE** — encoding di Fourier della griglia di coordinate |
| `cnn_model_v1_DIL.py` | **+DIL** — ResBlock con dilatazioni (1, 2) |
| `cnn_model_v1_GFF.py` | **+GFF** — Global Feature Fusion (concat di tutti i ResBlock → conv 1x1) |
| `cnn_model_PE_DIL_GFF.py` | tutti e tre |
| `cnn_model_v2.py` | PE + DIL, no GFF. La variante di riferimento |
| `cnn_model_v3.py` | **modello principale della tesi, importato in `train.py`.** 11 canali (rgb+edges+err+grid 2D), 2 ResBlock con dilatazioni (1, 2), residuo su base bicubica *oppure SRCNN frozen* (flag `base`, TODO 1A). Il ramo PE 3D + validità è stato **rimosso** (2026-10-17): nella pipeline non si passano depth/camera, quindi era sempre azzerato e inutile; lo stesso meccanismo PE/VE è comunque RULED OUT sul ramo LIIF — vedi `LIIF_model_v2_VE` sotto e [experiments-pe-ve-liif](experiments-pe-ve-liif.md). Di fatto ora ≡ `cnn_model_v1_DIL` + opzione base SRCNN |
| `cnn_model_claude.py` | variante pesante (RDB + channel attention + GFF, upscale x4 vero). Troppo pesante per la pipeline: **non usata** |
| `cnn_model_full.py` | l'eccezione: end-to-end non residuale, niente side-channel né skip bicubico |

## Famiglia LIIF (decoder implicito, arbitrary-scale)

Stessa filosofia (corpo a LR + residuo su base bicubica), ma testa PixelShuffle sostituita da un
decoder implicito (MLP 1x1 per-query su `feat`+`rel`+`cell`): un solo training, query a
qualsiasi risoluzione in una passata.

| File | Cosa aggiunge/cambia |
|---|---|
| `LIIF_model_v1.py` | base, single-sample (no local ensemble) |
| `LIIF_model_v1_LE.py` | **Local Ensemble** — 4 celle vicine pesate bilinearmente, continuità ai bordi cella |
| `LIIF_model_v1_LTE.py` | **LTE** (Lee & Jin CVPR22) — ampiezza/frequenza/fase predette dal contenuto invece di PE fisso |
| `LIIF_model_v2.py` | no feature unfolding (decoder più leggero, feat_dim invece di feat_dim*9). **Variante attiva in train.py** |
| `LIIF_model_v2_VE.py` | v2 + PE 3D (encoder) + View Encoding (decoder), flag `use_pe`/`use_ve` per ablation. **RULED OUT**, vedi [experiments-pe-ve-liif](experiments-pe-ve-liif.md). Non importata in `train.py` |

Nota di capacità (vale per entrambe le famiglie): variare la profondità/larghezza del corpo
(hidden dim, n. ResBlock, `mlp_depth` del decoder LIIF) non cambia le metriche in modo
apprezzabile — il collo di bottiglia è il segnale disponibile, non la capacità del modello. Vedi
[experiments-lowres-training](experiments-lowres-training.md).
