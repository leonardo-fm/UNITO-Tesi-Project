# CLAUDE.md

Thesis fork of 3D Gaussian Splatting. Everything base-3DGS (`scene/`, `gaussian_renderer/`,
`arguments/`, `submodules/`, etc.) is near-identical to upstream — out of scope unless told
otherwise. `train.py` is the exception: it is heavily modified and is the active workspace.

## Il progetto (inquadratura corrente)

**Non è super-resolution.** L'obiettivo è il **training 3DGS efficiente a bassa risoluzione**:
addestrare le Gaussiane renderizzando a risoluzione ridotta (meno pixel rasterizzati = meno
tempo e memoria) e recuperare il full-res con una piccola CNN specializzata sulla scena. La GT a
piena risoluzione esiste e serve solo come supervisione — la CNN ne ha bisogno.

Quindi la domanda non è "quale segnale aggiunge risoluzione?" (nessuno: le Gaussiane sono
band-limited, tutto il dettaglio sotto la risoluzione LR è allucinato dalla GT) ma
**"cosa condiziona il render LR perché sia più recuperabile?"**.

### Stato consolidato (2026-07-21)

A 7k iterazioni, immagini fino a 800x800, su più dataset:

> la CNN è **uguale o migliore della bicubica**, **sempre peggiore del 3DGS vanilla full-res**,
> ma **più veloce e con meno Gaussiane**.

**È un punto Pareto, non una vittoria.** Va riportato come "arrivo a −X dB in 1/3 del tempo".
La tabella giusta per la tesi è *3DGS full-res (costo X) vs 3DGS low-res + CNN (costo ~X/4)*,
e la figura giusta è una **curva qualità-vs-wall-clock**, non un PSNR a iterazioni uguali.

### Prossimi passi, in ordine

1. **Confronto iso-tempo.** Misura, non modellistica; può ribaltare la conclusione da solo.
   Trappola: non si killa il vanilla a T secondi — gli scheduler 3DGS sono ancorati alle
   iterazioni (`position_lr_max_steps`, `densify_until_iter`, `opacity_reset_interval`), un run
   troncato è un run rotto. Vanno lanciati due run *completi* di lunghezza diversa, con gli
   scheduler compressi in proporzione.
2. **Ginocchio della soglia di densificazione** (sotto). Tarare su UNA scena, verificare sulle
   altre — non scegliere il valore guardando le metriche che poi si riportano.
3. **Dare alla CNN i segnali di incertezza del rasterizzatore** (alpha accumulato, densità di
   Gaussiane per pixel, depth): l'errore 3DGS non è nell'immagine LR, ma il rasterizzatore lo sa.
4. **Togliere il `detach` sul render** (`train.py:253`) con peso piccolo e warmup, così le
   Gaussiane vengono ottimizzate anche per essere *facili da ricostruire*. È l'unica che può
   anche peggiorare le cose.

### Risultati acquisiti (non rifare)

- **Densificazione a bassa risoluzione:** il default `densify_grad_threshold=0.0002` è tarato su
  supervisione full-res e nel regime LR **sovra-densifica**. 0.0001 non cambia le metriche e
  costa di più; **0.0003 dà meno Gaussiane, più velocità e metriche invariate**. Meccanismo: il
  gradiente screen-space accumulato in `add_densification_stats` dipende dal dettaglio nel
  target, e il target è passa-basso — quelle Gaussiane la supervisione LR non le chiede. Quindi
  "uso meno Gaussiane" è efficienza rivendicabile, non un difetto subito.
- **La CNN non è il collo di bottiglia.** +2.79 dB sul bicubic con input pulito, ma solo +0.36 dB
  con input render 3DGS. Aumentare capacità non serve (64→256 hidden, 2→4 ResBlock: nulla). Il
  residuo da predire è **errore di ricostruzione 3DGS**, non alta frequenza mancante, e non è
  deducibile dalla sola immagine LR.
- **Il codice di valutazione è assolto.** lego vanilla a 7k → PSNR 30.96 / SSIM 0.944 /
  LPIPS 0.075, valori sani. `compute_metrics` è corretto (clamp, LPIPS `normalize=True`, SSIM
  gaussiana 11x11 sigma 1.5). Il PSNR ~21 su scena reale è scena difficile o esposizione
  per-foto, **non** un bug. Diagnostico mai eseguito: fit affine per-canale render→GT prima
  delle metriche.
- **Costo della CNN:** il corpo gira tutto a risoluzione LR, quindi il tempo va come
  `pixel_output / scale²`, più ~5.5 ms fissi di overhead (lanci di kernel, Adam, Python del
  `forward`). Conseguenza: **×4 costa 4 volte meno di ×2** a parità di uscita, ed è anche la
  direzione giusta per la tesi.
- **RULED OUT:** `LearnableDownsampler` (nessun guadagno nella pipeline vera — le Gaussiane
  stanno in mezzo e cancellano il segnale codificato); multi-frame / sub-pixel shifting (render
  band-limited, nessuna informazione nuova); gradient-aware CUDA upscaling (arXiv 2503.14171,
  ~+0.25 dB a ×4, il suo vantaggio è la velocità non la qualità).

### Metodo da rispettare

Cambiare **una variabile sola** per test, e misurare **sempre** il baseline banale (bicubic sullo
stesso identico input) accanto al modello. Senza quel confronto i numeri assoluti non dicono
nulla — è così che è emerso che la CNN era quasi un no-op nella pipeline.

Attenzione ai confronti non validi: `evaluate_dataset_on_gt` dà alla CNN `downscale(gt_image)`,
cioè la ground truth della vista stessa. È un **oracolo / upper bound**, non novel-view
synthesis: non va messo in tabella accanto al 3DGS.

## `train.py`

Il file di lavoro. Punti chiave:

- `USE_CUSTOM_MODEL` (riga ~93) sceglie tra training vanilla e path CNN; `scale_factor` (~94) è
  2 con la CNN, 1 senza.
- Modello importato a riga 34: `from cnn_models import cnn_model_v3 as cnn_model`. **Ma gira in
  fallback** — `cnn_upscale` (~843) chiama `model(image)` senza `invdepth`/`camera`, quindi il PE
  3D è azzerato e v3 si comporta come un v2 senza PE. I risultati recenti sono di *quello*.
- `ITERATION_SWAP`: curriculum a due fasi — prima la CNN si allena su `downscale(gt_image)`
  (dominio pulito), poi passa al render 3DGS vero via `upscale_function`. Serve contro il domain
  gap.
- Loss CNN: `0.75·L1 + 0.25·get_spatial_high_freq_loss_pct(..., 20%)` (maschera passa-alto
  circolare in FFT, antitrasformata, MSE sul residuo).
- `evaluate_dataset` valuta sulle test cam col path CNN; `evaluate_dataset_on_gt` è l'oracolo.
- Micro-sprechi noti e non corretti: la maschera FFT viene ricostruita a ogni chiamata (è
  cacheabile: dipende solo da H, W, percentuale); `ema_psnr_for_log_cnn` costruisce il grafo
  invece di stare sotto `no_grad`; manca `separate_sh` nella render call di `evaluate_dataset`.
- Artefatti legacy da ignorare: wiring del `LearnableDownsampler`, `patch_size`/`patch_offset`
  (attualmente `patch=1.0`, quindi inerti), `bicubic_upscale_with_gt` calcolato e poi sovrascritto
  a riga ~243, `EDSR_upscale`, `tangent_upscale*`, `compute_gaussian_residual`.

## `cnn_models/`

Tutte le varianti condividono il nome classe `GaussianImplicitUpscaler` e la firma
`forward(x_lr) -> dict` con chiave `"image"`, quindi sono **intercambiabili cambiando una riga di
import**.

Template comune (tutte tranne `cnn_model_full.py`), costruito dentro `forward()` dal solo `x_lr`:
side-channel concatenati alla RGB LR (mappa di edge stile Sobel, mappa di errore
`x_lr - down↓up`, griglia di coordinate); `ResBlock` = due conv 3x3 + LeakyReLU(0.2) con
residuo; **ricostruzione residuale su base bicubica** (l'uscita del PixelShuffle si *somma* a
`bicubic(x_lr)`, con l'ultima conv a zero-init → la rete parte come no-op e impara solo il
residuo). Il corpo lavora tutto a risoluzione LR: solo il PixelShuffle finale porta a piena
risoluzione (da cui il modello di costo sopra).

| File | Cosa aggiunge |
|---|---|
| `cnn_model_v1.py` | **BASE** — 11 canali di input, 2 ResBlock standard |
| `cnn_model_v1_PE.py` | **+PE** — encoding di Fourier della griglia di coordinate |
| `cnn_model_v1_DIL.py` | **+DIL** — ResBlock con dilatazioni (1, 2) |
| `cnn_model_v1_GFF.py` | **+GFF** — Global Feature Fusion (concat di tutti i ResBlock → conv 1x1) |
| `cnn_model_PE_DIL_GFF.py` | tutti e tre |
| `cnn_model_v2.py` | PE + DIL, no GFF. La variante di riferimento |
| `cnn_model_v3.py` | come v2 ma **PE su coordinate 3D mondo** (unproiezione della depth) invece che su pixel 2D. Mai valutato davvero (vedi sopra) |
| `cnn_model_claude.py` | variante pesante (RDB + channel attention + GFF, upscale x4 vero). Troppo pesante per la pipeline: **non usata** |
| `cnn_model_full.py` | l'eccezione: end-to-end non residuale, niente side-channel né skip bicubico |

## Fuori scope

- `autoencoder/` — legacy (`cnn_model*.py`, `model.py`, `test*_upscale.py`, `check.py`,
  `compare_metrics.py`, `main.py`, `resize*.py`). Il suo `test_images/` è ancora usato come
  sorgente di immagini di test.
- `cnn_test.py` — harness single-image standalone (train + eval di un upscaler su una sola
  immagine, disaccoppiato dalle Gaussiane). Utile come banco isolato; **ha ancora il bug LPIPS**
  (`normalize` mancante).
- `cnn_test_2.py`, `cnn_models/learnable_downsampler.py` — artefatti dell'esperimento
  LearnableDownsampler, ruled out.

## Nota

La licenza (`LICENSE.md`, Inria/MPII) è non-commerciale, solo ricerca — segnalarlo prima di
suggerire qualunque riuso commerciale.
