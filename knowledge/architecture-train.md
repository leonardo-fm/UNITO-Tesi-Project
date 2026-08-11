# `train.py`

Il file di lavoro attivo (a differenza di `scene/`, `gaussian_renderer/`, `arguments/`,
`submodules/`, near-identici a upstream 3DGS e fuori scope salvo indicazione contraria). Punti
chiave:

- `USE_CUSTOM_MODEL` (riga ~93) sceglie tra training vanilla e path CNN; `scale_factor` (~94) è
  2 con la CNN, 1 senza.
- Modello importato a riga 34-35: attualmente `from cnn_models import LIIF_model_v2 as
  liif_model` (plain, senza PE/VE — vedi [experiments-pe-ve-liif](experiments-pe-ve-liif.md) sul
  perché la variante `LIIF_model_v2_VE` è stata scartata). `cnn_model_v3` resta importato ma **gira
  in fallback** se selezionato. `cnn_upscale` (~887) chiama `model(image)` senza `invdepth`/
  `camera`; la riga alternativa `model(image, invdepth=render_pkg["depth"], camera=camera)` è
  commentata accanto (~901) e va scommentata a mano se si riattiva un modello che usa PE/VE
  (es. `LIIF_model_v2_VE`) — non c'è switch automatico basato sul modello importato.
- `ITERATION_SWAP`: curriculum a due fasi — prima la CNN si allena su `downscale(gt_image)`
  (dominio pulito), poi passa al render 3DGS vero via `upscale_function`. Serve contro il domain
  gap. Attualmente disabilitato (commentato), il path usa sempre il render vero.
- Loss CNN: attualmente **pura L1** (`lambda_loss=1`, ~riga 294); `loss_spatial` viene comunque
  calcolata e moltiplicata per zero (4 FFT full-res buttate a iterazione — spreco noto).
- Path densify CNN: `residual_map = contrast_deficit_map(...)` (~270, sotto `no_grad`) →
  `compute_gaussian_residual` proietta per-gaussiana → `add_densification_cnn_stats` accumula
  ogni iterazione (~400) → `compute_densify_verdict` fonde i tre voti alla densify. In
  `gaussian_model.py`: maschera singola sul verdetto (colonna 3), AND commentato accanto.
  Dettagli meccanica in [experiments-cnn-guided-densify](experiments-cnn-guided-densify.md).
- `evaluate_dataset` valuta sulle test cam col path CNN; `evaluate_dataset_on_gt` è l'oracolo
  (attenzione: non va messo in tabella accanto al 3DGS, vedi
  [method-and-scope](method-and-scope.md)).
- Micro-sprechi noti e non corretti: `ema_psnr_for_log_cnn` costruisce il grafo invece di stare
  sotto `no_grad`; manca `separate_sh` nella render call di `evaluate_dataset`;
  `bicubic_upscale_with_gt` (~244) gira anche in vanilla con risultato inutilizzato.
- Artefatti legacy da ignorare: wiring del `LearnableDownsampler`, `patch_size`/`patch_offset`
  (default `patch=1.0`, quindi inerti salvo test espliciti), `EDSR_upscale`, `tangent_upscale*`,
  lo stub morto `model_forward`/`_view_dirs_cache` (righe ~866-883, superato da
  `LIIF_model_v2_VE.compute_view_dirs` che ha però la sua cache interna e il proprio esito
  negativo).
