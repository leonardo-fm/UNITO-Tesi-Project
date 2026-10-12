# Prossimi passi, in ordine

1. **Riconferma del voto ancorato** a ×2 e ×4 (il 21.62/703k era col 2-su-3) + verifica su
   seconda scena (lego) che non regali qualità dove il vanilla va già bene.
2. **Confronto iso-tempo.** Misura, non modellistica; può ribaltare la conclusione da solo.
   Trappola: scheduler ancorati alle iterazioni → due run *completi* di lunghezza diversa con
   scheduler compressi, mai un run troncato.
3. **Diagnostico affine** sulla scena difficile (PSNR ~21 inchiodato mentre SSIM/LPIPS si
   muovono): fit affine per-canale render→GT prima delle metriche, due numeri stampati.
   **IN CORSO (2026-08-11)**, vedi [experiments-affine-diagnostic](experiments-affine-diagnostic.md):
   strumento pronto (`affine_corrected_psnr` + riga `PSNR_affine` in `evaluate_dataset`). Su
   **bicycle** (scena buona) l'affine guadagna solo +0.42 dB → tetto strutturale, non esposizione.
   Manca la riga sulla **scena difficile a 21 dB**: è quel numero che decide se aprire il 3b.
   - **3b (solo se il 3 conferma il problema):** correzione per-camera **a training-time**, non
     solo diagnostica — un piccolo termine affine (o solo esposizione/luminanza) per camera,
     imparato insieme alla scena (stile appearance embedding NeRF-in-the-wild/GLO), per assorbire
     la variazione di esposizione/white-balance tra foto senza buttare via il colore. Idea
     scartata in partenza: allenare tutto solo su luminanza — non risolve l'esposizione (che vive
     comunque nel canale di luminanza) e perde i bordi isoluminanti (colore a parità di
     luminosità), quindi rischia di peggiorare la geometria invece di migliorarla. Non testato,
     stima non confermata.
4. ~~**Togliere il `detach` sul render** con peso piccolo e warmup~~ — **FATTO / RULED OUT
   (2026-08-12)**, vedi [experiments-render-grad-to-gaussians](experiments-render-grad-to-gaussians.md).
   `grad_scale_tensor` + `RENDER_GRAD_*` in `train.py` (peso 0.1, warmup 5000). Il gradiente SR
   verso le gaussiane non è una leva di qualità: passa solo dalla densify (conteggio) e a
   iso-conteggio piazza uguale o un filo peggio del gradiente puro. Warmup 15000 = neutro (coincide
   con `densify_until_iter`).
5. ~~**Disaccoppiare `size_threshold` da `opacity_reset_interval`**~~ — **FATTO / RULED OUT
   (2026-08-11)**, vedi [experiments-size-prune-decouple](experiments-size-prune-decouple.md).
   Modifica implementata (costanti `SIZE_PRUNE_*` in `train.py`), ma il size-prune da solo (reset
   off) è **neutro**: LPIPS 0.2890→0.2875, PSNR −0.056 dB, SSIM piatto. L'ipotesi che fosse il
   size-prune mancante a costare il salto LPIPS di `densify custom` non regge — il colpevole è
   altrove.
6. **LIIF + densify CNN-guidato (`USE_CUSTOM_DENSIFY_AND_PRUNE`) con opacity reset riattivato**
   (invece di disattivato come finora, `experiments-cluster-baseline-bicycle.md`): capire se si
   riesce a far convivere le due cose senza cadere nell'estinzione di massa documentata in
   `experiments-lowres-training.md` (gradiente di opacità ~scale² più debole a LR, gaussiane
   sub-pixel che non recuperano dopo il reset). Se funziona, si riottiene anche il prune per
   dimensione (punto 5) come effetto collaterale positivo del reset attivo, senza doverlo
   disaccoppiare a mano.

Nota (2026-08-10): `size_threshold` (train.py:424) è tarato su upstream 3DGS per aspettare il
primo ciclo di opacity reset prima di potare per dimensione (le gaussiane grandi a inizio
training sono coperture legittime, non difetti). Alzare `opacity_reset_interval` oltre la durata
del training per disattivare il reset (`densify custom`) riusa la stessa condizione e spegne
*anche* il prune per dimensione per tutto il training — effetto collaterale non voluto, non
un'ablation pulita. Coerente con la firma nei risultati: LIIF/bicubica con `densify custom`
perdono molto più in LPIPS (~15-17% relativo) che in PSNR (~1%) rispetto a `densify vanilla` —
segnale di perdita di alta frequenza specifica, non degrado uniforme (vedi
`experiments-cluster-baseline-bicycle.md`).

## Rami chiusi (fuori da questa lista, non riaprire senza nuova idea)

- **PE 3D + View Encoding (VE) nel decoder LIIF**: esplorazione laterale (non originariamente in
  questa lista), chiusa il 2026-08-09 come RULED OUT. Dettagli in
  [experiments-pe-ve-liif](experiments-pe-ve-liif.md).
