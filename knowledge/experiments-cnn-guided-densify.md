# Densify guidata dalla CNN — RICETTA FUNZIONANTE (2026-07-23)

Il filone più maturo. Meccanica attuale (tutta in `compute_densify_verdict`, train.py):

- **Accumulo multi-vista** del residuo CNN per-gaussiana (`residual_accum`/`denom_cnn` in
  `gaussian_model.py` + `add_densification_cnn_stats`), simmetrico al gradiente 3DGS: media
  sulla finestra di 100 iterazioni, azzerato a ogni postfix. Fix del bias single-view.
- **Il residuo giusto è il DEFICIT DI CONTRASTO** (`contrast_deficit_map`:
  `relu(σ_gt−σ_render)/(σ_gt+0.01)`, finestra gaussiana 11x11). La discriminante non è la
  frequenza ma il **contrasto**: l'albero contro il cielo si densifica da solo, quello
  verde-su-verde ha errore L1 basso a *tutte* le frequenze e serve la normalizzazione per varianza.
- **Fusione = gradiente necessario + confermatori in OR**:
  `vote_grad & (vote_res | vote_foot)`, dove `vote_foot` è il footprint screen-space
  (`max_radii2D`, già finestrato). I confermatori sono sogliati al quantile `1-frac`
  (frac = selettività del criterio 3DGS) → budget vanilla.

**Risultato** (scena difficile ~21 dB): PSNR 21.62 / SSIM 0.695 / LPIPS 0.313 con **703k
gaussiane** vs ~21.4 / 2M del densify vanilla in pipeline — metriche pari o meglio con 1/3
delle gaussiane. (Ottenuto col 2-su-3 puro; da riconfermare con la versione ancorata.)

## Segnali/fusioni FALLITI (non riprovare)

- **L1**: cieco a basso contrasto.
- **HF-FFT**: equivalente a L1, l'errore post-CNN è già tutto alta frequenza.
- **1−SSIM**: i bordi disallineati fanno SSIM ≈ −1 e rubano il budget.
- **AND-hard**: veto → affama la densificazione.
- **Blending a ranghi** (α·rank+...): terribile.
- **2-su-3 puro**: esplode a ×4 — la coppia deficit+footprint è tutta relativa e si
  autoconferma; a LR le gaussiane grandi sono *corrette*, il footprint da solo non è un sintomo.

Vedi anche [experiments-pe-ve-liif](experiments-pe-ve-liif.md) per un'altra categoria di segnali
falliti (geometrici, non fotometrici) testata sul ramo LIIF.
