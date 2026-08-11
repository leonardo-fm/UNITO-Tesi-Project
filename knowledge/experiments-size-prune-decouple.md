# Prune per dimensione sganciato da opacity_reset_interval — scena bicycle, 30k iter (2026-08-11)

## Contesto (roadmap punto 6)

Upstream 3DGS lega il prune per dimensione (`size_threshold` in `densify_and_prune`) al primo
ciclo di opacity reset: `size_threshold = 20 if iteration > opt.opacity_reset_interval else None`
(`train.py:428`). Con `densify custom` (opacity reset disattivato spingendo
`--opacity_reset_interval 31000` oltre la durata del training) la condizione non è mai vera →
il prune per dimensione **non scatta mai** per tutto il training. Sospetto: è questo a costare il
salto LPIPS di `densify custom` (~15-17% relativo peggio in LPIPS vs `densify vanilla`, contro ~1%
in PSNR — vedi `experiments-cluster-baseline-bicycle.md`).

## Modifica

Sganciato il prune per dimensione dall'`opacity_reset_interval`, con costanti proprie in
`train.py` (blocco "COSE MIE", righe ~100-102):

    SIZE_PRUNE_FROM_ITER = 3000  # iterazione dopo cui il prune per dimensione è attivo
    SIZE_PRUNE_INTERVAL = 100    # ogni quante iterazioni potare per dimensione
    MAX_SCREEN_SIZE = 20         # size_threshold in screen space

    size_threshold = MAX_SCREEN_SIZE if (iteration > SIZE_PRUNE_FROM_ITER and iteration % SIZE_PRUNE_INTERVAL == 0) else None

Con i default (3000/100/20) replica il comportamento upstream. Vincoli: il blocco resta gated da
`iteration % densification_interval == 0` (100) e `iteration < densify_until_iter` (15000), quindi
`SIZE_PRUNE_INTERVAL` va tenuto multiplo di 100 o non scatta mai, e il prune gira solo fino a 15k.

## Risultati

Baseline di confronto: **LIIF densify custom** (reset off, size-prune mai attivo, codice vecchio),
da `experiments-cluster-baseline-bicycle.md`.

| Config | PSNR | SSIM | LPIPS | NG | Tempo |
|---|---|---|---|---|---|
| Baseline (reset off, size-prune OFF) | 26.1166 | 0.7539 | 0.2890 | 1,374,627 | 33:48 |
| Reset ON + densify CNN + size-prune ON (**tutti e due**) | 26.1410 | 0.7505 | 0.2959 | 1,112,464 | 31:47 |
| Reset off + size-prune ON (ablation pulita punto 6) | 26.0605 | 0.7530 | 0.2875 | 1,432,984 | 33:48 |

## Letture

- **Riattivare l'opacity reset con densify CNN-guidato non fa esplodere la scena.** La paura
  dell'estinzione di massa a LR (`experiments-lowres-training.md`) non si materializza in modo
  catastrofico: NG cala del 19% (1.37M → 1.11M) ma la scena regge, non crolla a zero.
- **Ma non conviene.** PSNR piatto (+0.024 dB, rumore), SSIM giù (−0.0034), LPIPS **peggio del
  ~2.4%** (0.2890 → 0.2959): si perde proprio l'alta frequenza. In cambio modello più
  piccolo/veloce (−19% NG, −6% tempo). Punto Pareto diverso su PSNR/tempo/NG, ma passo indietro
  sulla metrica percettiva che è lo scopo del progetto. Conferma: **avere tutti e due non fa bene.**
- **Nota metodologica**: il run "tutti e due" cambia *due* variabili insieme (reset ON + size-prune
  ON), non è l'ablation pulita del punto 6.
- **Ablation pulita punto 6 (reset off + size-prune ON) → sostanzialmente neutra.** Rispetto alla
  baseline: LPIPS migliora appena (0.2890 → 0.2875, −0.5%), PSNR cala un filo (−0.056 dB), SSIM
  piatto, NG +58k. **L'ipotesi che fosse il size-prune mancante a costare il salto LPIPS di
  `densify custom` NON regge**: riattivare il prune per dimensione da solo, col reset spento, non
  recupera il gap LPIPS verso `densify vanilla`. Il colpevole del salto LPIPS è altrove (il reset
  in sé, o l'interazione reset+densify, non il size-prune).

## Decisione

Punto 6 chiuso come **neutro/RULED OUT**: sganciare il size-prune dall'opacity_reset e riattivarlo
con reset off non muove le metriche in modo utile. La modifica al codice resta (è comunque più
pulita dell'aggancio implicito), ma non è una leva. Il salto LPIPS di `densify custom` non è
spiegato dal size-prune mancante.

## Comandi

- Tutti e due: `python3 train.py -s ../../shared/merlino/images_4 --eval` (reset normale default 3000)
- Ablation pulita punto 6: `python3 train.py -s ../../shared/merlino/images_4 --eval --opacity_reset_interval 31000`
