# Opzione A: detach vs no-detach — campagna completa 9 scene (2026-10-13)

**Domanda.** Conviene far risalire il gradiente della loss full-res (SR) fino alle gaussiane
(*no-detach*, loss unica end-to-end) invece di staccarlo (*detach*, baseline verificata con due
loss separate)?

**Setup.** Flag `--single_loss_no_detach` + `--sr_loss {l1,l2,dssim}` in `train.py`. Modello
`cnn_model_v3`. Mip-NeRF360, images_4 (x2) e images_2 (x4), 30k iter. Metriche allineate
3dgs-original (PSNR/SSIM 3DGS, LPIPS lpipsPyTorch *2-1, FPS warm-up3+100). Confronto a parità di
loss: **no-detach+D-SSIM vs detach+D-SSIM**. Singolo seed. Risultati nei file:
`experiments/optionA/` (bonsai), `experiments/optionA_bicycle/` (bicycle),
`experiments/batch_7scenes_nodetach/` + `experiments/batch_7scenes/` (le altre 7, no-detach e
detach rispettivamente).

## Esito (D-SSIM vs D-SSIM, PSNR a 30k)

| scena | ND x2 | DET x2 | Δ x2 | NG(det,x2) | vince |
|---|---|---|---|---|---|
| counter | 28.78 | 28.36 | +0.41 | 565k | **no-detach** |
| room | 32.34 | 31.03 | +1.30 | 662k | **no-detach** |
| bonsai | 31.53 | 31.06 | +0.47 | 876k | **no-detach** |
| kitchen | 30.26 | 29.37 | +0.89 | 1.06M | **no-detach** |
| garden | 26.12 | 25.86 | +0.26 | 1.95M | **no-detach** |
| — soglia NG ≈ 2.0M — | | | | | |
| flowers | 20.51 | 21.33 | −0.81 | 2.15M | **detach** |
| treehill | 21.90 | 22.25 | −0.34 | 2.71M | **detach** |
| stump | 25.25 | 26.14 | −0.90 | 3.26M | **detach** |
| bicycle | 23.86 | 24.33 | −0.47 | 3.34M | **detach** |

SSIM e LPIPS concordano sempre col segno del ΔPSNR. A x4 il vincitore per scena è identico
(stessa separazione: ND max garden 1.39M < DET min flowers 1.51M).

## Conclusione: il predittore è la complessità geometrica (#gaussiane), non il PSNR

Separazione **netta a 9/9** sul numero di gaussiane che la scena richiede, con gap pulito
1.95M → 2.15M:

- **Scene "a geometria buona"** (NG < ~2M: indoor + garden, superfici definite) → **no-detach
  vince**, con vantaggio che cresce fino a +1.3 dB, e spesso con *meno* gaussiane. Far arrivare il
  gradiente full-res alle gaussiane le raffina utilmente.
- **Scene "a geometria difficile"** (NG > ~2M: vegetazione fitta / outdoor unbounded, profondità
  ambigua) → **detach vince**. Il gradiente SR via CNN è un segnale fuorviante per le gaussiane e
  destabilizza (instabilità picco-15k→crollo-30k documentata su bicycle). Meglio tenere il
  gradiente di render pulito.

**Falsificata** la prima ipotesi "PSNR alto → no-detach": stump ha PSNR ~26 (sopra soglia) ma
vince il detach — il PSNR non misura la *difficoltà geometrica*. Il #gaussiane sì
(Pearson qualità↔vantaggio-no-detach col PSNR = +0.92 ma con l'outlier stump; col #gaussiane la
separazione è perfetta).

## Nota densify (perché L1/L2 in no-detach collassano)

In no-detach il segnale di densify (`viewspace_point_tensor.grad`, train.py:289) è il gradiente
della loss SR filtrato dalla CNN. Con **MSE** il gradiente si spegne (→ NG ~140-160k, collasso);
con **L1** resta ±1 ma debole (→ ~400-590k); il termine **D-SSIM** (anche solo al 20% dentro
`(1-λ)L1 + λ(1-SSIM)`) produce gradienti strutturali grandi e localizzati che mantengono viva la
densificazione (→ NG pieno). Vedi 2×2 bonsai/bicycle in `3dgs-original/test/RISULTATI.md`.

## Costo

FPS ↔ #gaussiane: tempo/frame lineare nel #gaussiane, ~4.4 ms/Mgauss + ~4.8 ms fissi (overhead
CNN), R²≈0.98. La loss non ha costo proprio: il D-SSIM è più lento solo perché genera più gaussiane.

## Takeaway per la tesi

La scelta detach/no-detach **non è universale**: dipende dalla scena, con regola operativa
"#gaussiane ≷ ~2M". Questo supera e precisa il vecchio RULED-OUT
[experiments-render-grad-to-gaussians](experiments-render-grad-to-gaussians.md) (che su bicycle —
scena difficile — concludeva giustamente "no-detach non aiuta"): su scene a geometria buona il
no-detach+D-SSIM è invece la config migliore *ed* efficiente.
