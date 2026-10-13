# TODO — test futuri (solo UNITO-Tesi)

> Stato base: pipeline ripulita e **verificata funzionante** end-to-end il 2026-10-12
> (bonsai `images_4`, CNN ×2, 30k → PSNR 30.85 / SSIM 0.924 / LPIPS 0.177, in linea col
> riferimento `3dgs-original/outputs/confronto_upscale_slack.txt`: 30.96 / 0.927 / 0.171).
> Scena rapida per i test: **bonsai** (`/shared/nerf_real_360/bonsai`, `--images images_4`).
> Metodo: una variabile alla volta, baseline sempre presente.

## 1. SRNet — fine tuning, da verificare
SRNet usato come upscaler al posto della bicubica. Due test distinti:

- **1a — SRNet come base dell'upscaler (geometria frozen).**
  Sostituire la base bicubica del modulo di upscaling con SRNet, su **geometria 3DGS congelata**
  (frozen), e verificare se il risultato è **migliore o peggiore** della base bicubica attuale.
  - [ ] integrare SRNet come base/ramo dell'upscaler
  - [ ] run su geometria frozen, confronto vs bicubica (PSNR/SSIM/LPIPS)
  - [ ] conclusione: SRNet-base meglio o peggio della bicubica?

- **1b — "3DGS + SRNet" senza detach (gradiente che risale alle gaussiane).**
  Usare SRNet **direttamente senza stop-gradient**: il gradiente di SRNet risale fino alle
  gaussiane, quindi il 3DGS viene ottimizzato/controllato direttamente attraverso SRNet
  (niente `render_pkg_detached`).
  - [ ] variante del loop con render NON detached verso l'upscaler SRNet
  - [ ] verificare stabilità e qualità vs il path detached standard
  - Nota: affine al già RULED-OUT "render-grad-to-gaussians" (no-detach) ma con SRNet specifico;
    vale la pena rifarlo con questa rete.

## 2. Transformer — upscaler a base transformer
Aggiungere un **upscaler basato su transformer** (stile SwinIR) come variante selezionabile,
in alternativa a `cnn_model_v3`.
- [ ] nuova architettura in `cnn_models/` con la stessa interfaccia (`GaussianImplicitUpscaler`,
      forward che ritorna `{"image","residual_map"}`, residuo su base, last-layer zero-init)
- [ ] test su bonsai ×2, confronto vs CNN e baseline
- [ ] valutare costo (tempo/FPS) oltre alla qualità

## 3. Lanczos — nuove baseline non-apprese
Aggiungere **Lanczos** (e il **lineare**) come nuove baseline di confronto, accanto a
bicubica/CNN, nelle tabelle.
- [ ] implementare upscale Lanczos e lineare come baseline non-learned
- [ ] inserirle nelle tabelle di confronto (come la riga "bicubica x2")
- [ ] verificare se Lanczos batte la bicubica come base/baseline

## 4. Blend L1 + L2 nella loss dell'upscaler
Ora la loss dell'upscaler è **solo MSE** (allineamento alla tesi, eq. 5.3). Testare un
**blend pesato**: `loss_sr = α·L1 + (1−α)·L2`.
- [ ] parametrizzare α (es. sweep 0.0 → 1.0) in `train.py` (attuale: `F.mse_loss`)
- [ ] sweep su bonsai ×2, trovare l'α migliore su PSNR/SSIM/LPIPS
- [ ] conclusione: il blend batte l'MSE puro? con che α?
