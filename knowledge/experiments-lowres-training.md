# Risultati acquisiti sul training a bassa risoluzione (non rifare)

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
  **Conferma indipendente (2026-08-09):** stesso pattern osservato sul decoder implicito LIIF —
  `mlp_depth=1` vs `mlp_depth=3` (LIIF_model_v2, senza PE/VE) danno metriche indistinguibili
  (PSNR 26.12 vs 26.18, LPIPS identico 0.2890). La capacità del decoder non è mai il fattore
  limitante in questo regime, né per la CNN né per l'implicit decoder. Vedi
  [experiments-pe-ve-liif](experiments-pe-ve-liif.md).

- **Il codice di valutazione è assolto.** lego vanilla a 7k → PSNR 30.96 / SSIM 0.944 /
  LPIPS 0.075, valori sani. `compute_metrics` è corretto (clamp, LPIPS `normalize=True`, SSIM
  gaussiana 11x11 sigma 1.5). Il PSNR ~21 su scena reale è scena difficile o esposizione
  per-foto, **non** un bug. Diagnostico mai eseguito: fit affine per-canale render→GT prima
  delle metriche.

- **Costo della CNN:** il corpo gira tutto a risoluzione LR, quindi il tempo va come
  `pixel_output / scale²`, più ~5.5 ms fissi di overhead (lanci di kernel, Adam, Python del
  `forward`). Conseguenza: **×4 costa 4 volte meno di ×2** a parità di uscita, ed è anche la
  direzione giusta per la tesi.

- **Niente opacity reset nei run CNN/LR.** Il reset (opacità→0.01, prune <0.005 ogni 100 iter)
  è un test di sopravvivenza tarato sul full-res: a LR il gradiente di opacità è ~scale² più
  debole (meno pixel per gaussiana) e molte gaussiane sono sub-pixel (gradiente ~0, non possono
  recuperare) → estinzione di massa. Caveat: disabilitarlo alzando `opacity_reset_interval`
  spegne silenziosamente anche `size_threshold` (prune degli splat >20px, train.py ~406).

## RULED OUT

- **`LearnableDownsampler`**: nessun guadagno nella pipeline vera — le Gaussiane stanno in mezzo
  e cancellano il segnale codificato.
- **Multi-frame / sub-pixel shifting**: render band-limited, nessuna informazione nuova.
- **Gradient-aware CUDA upscaling** (arXiv 2503.14171): ~+0.25 dB a ×4, il suo vantaggio è la
  velocità non la qualità.
- **PE 3D (posizione, unprojection depth→mondo) e VE (view encoding, direzione di vista)** nel
  decoder implicito LIIF (2026-08-09): peggiorano PSNR/SSIM/LPIPS in modo monotono rispetto al
  baseline senza side-channel geometrici, anche con decoder verificato geometricamente corretto
  e capacità esclusa come causa. Dettagli e numeri completi in
  [experiments-pe-ve-liif](experiments-pe-ve-liif.md).
