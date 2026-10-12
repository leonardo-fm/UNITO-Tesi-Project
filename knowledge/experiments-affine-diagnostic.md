# Diagnostico affine: il tetto PSNR è esposizione o struttura? — 30k iter (2026-08-11)

## Contesto (roadmap punto 3)

Firma ricorrente: PSNR ~inchiodato mentre SSIM/LPIPS si muovono (vedi
`experiments-count-vs-placement.md`: da 1.37M a 3.24M gaussiane il PSNR fa +0.09 dB, LPIPS/SSIM
volano). Ipotesi: parte del tetto PSNR è **esposizione/white-balance per-camera** (variazione tra
le foto GT), che vive nel PSNR (MSE) ma non tanto in SSIM/LPIPS. Test: fit affine per-canale
render→GT *prima* delle metriche, e confronto col PSNR grezzo.

## Strumento

`affine_corrected_psnr(image, gt)` in `train.py`: fitta ai minimi quadrati `a_c·render_c + b_c ≈
gt_c` per canale RGB (rimuove scala+offset globali = esposizione/WB), applica, clampa, ricalcola
PSNR. Stampato in `evaluate_dataset` come riga `PSNR_affine` accanto a `PSNR` — non tocca le
metriche vere, si stampa da solo a fine di ogni run. `PSNR_affine − PSNR` = quanto del tetto è
esposizione/WB recuperabile da un affine globale.

## Risultati

| Scena | Config | PSNR | PSNR_affine | Δ affine | SSIM | LPIPS | NG |
|---|---|---|---|---|---|---|---|
| bicycle | LIIF AND densify custom (reset off) | 26.0954 | 26.5122 | **+0.42** | 0.7527 | 0.2887 | 1,385,265 |

## Letture

- **Su bicycle il tetto PSNR è strutturale, non esposizione.** L'affine per-canale guadagna solo
  +0.42 dB su una scena che già va bene (~26, LPIPS a livello vanilla): esposizione/WB sono un
  contributo minore, il residuo è geometria/dettaglio. Questo è il **riferimento "scena buona"**.
- **NON chiude il punto 3.** Bicycle non è la scena target: il fenomeno "PSNR inchiodato a ~21
  mentre SSIM/LPIPS si muovono" vive sulla **scena difficile**, non testata qui. Il diagnostico
  discrimina proprio lì: affine +4 dB (21→25) ⟹ esposizione (apre il 3b, correzione per-camera a
  training-time); affine +0.4 come bicycle ⟹ struttura anche lì (3b inutile, guardare altrove).

## Prossimo passo

Girare lo stesso diagnostico sulla scena difficile (PSNR ~21) e riempire una seconda riga. È quel
numero che decide se aprire il punto 3b.
