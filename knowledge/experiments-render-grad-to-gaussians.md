# Gradiente SR (CNN) che risale alle gaussiane — 30k iter, bicycle (2026-08-12)

## Contesto (roadmap punto 4)

Finora il render passa alla CNN **detachato**: la CNN si allena, ma la loss SR non corregge la
geometria. Idea del punto 4: togliere il detach con **peso piccolo + warmup**, così il gradiente
della loss SR risale al rasterizzatore e alle gaussiane. È l'unica modifica che può anche
peggiorare, quindi peso basso e acceso solo dopo che la CNN è sensata.

## Strumento

`grad_scale_tensor(v, w)` in `train.py`: valore invariato (`== v`), ma il gradiente che oltrepassa
il nodo verso le gaussiane è moltiplicato per `w`; `w=0` ≡ `v.detach()` (storico). La CNN a valle
riceve gradiente pieno, si scala solo ciò che attraversa il render. `loss.backward(retain_graph=…)`
tiene il grafo del render quando `w>0`, così la backward SR (che aggiorna la CNN) lo riattraversa e
somma alle gaussiane il contributo scalato. Costanti: `RENDER_GRAD_WEIGHT` (peso a regime),
`RENDER_GRAD_WARMUP` (iter da cui parte), `RENDER_GRAD_RAMP` (rampa lineare).

**Effetto collaterale voluto-noto:** il gradiente SR ricade anche in `viewspace_point_tensor.grad`,
che `add_densification_stats` legge → con `USE_CUSTOM_DENSIFY_AND_PRUNE` attivo la densify vede una
componente SR-driven. È proprio da qui che passa quasi tutto l'effetto misurato (vedi sotto).

## Risultati (LIIF AND densify custom, reset off, bicycle)

| Config | PSNR | SSIM | LPIPS | NG |
|---|---|---|---|---|
| baseline (detach, thr 0.0002) | 26.0954 | 0.7527 | 0.2887 | 1,385,265 |
| SR grad w=0.1, **warmup 15000** | 26.1164 | 0.7531 | 0.2889 | 1,412,083 |
| SR grad w=0.1, **warmup 5000** | 26.1193 | 0.7537 | 0.2871 | 1,458,017 |
| baseline thr 0.00019 | 26.1993 | 0.7569 | 0.2840 | 1,519,809 |
| baseline thr 0.00018 | 26.0997 | 0.7590 | 0.2782 | 1,637,577 |

Baseline pura al variare del threshold = curva LPIPS-vs-conteggio di riferimento (1.385M→0.2887,
1.519M→0.2840, 1.637M→0.2782).

## Letture

- **Warmup 15000 = neutro perché coincide con `densify_until_iter` (default 15000).** Il gradiente
  si accende *quando la densify si spegne*: non tocca il piazzamento e agisce solo nel refinement a
  peso 0.1 → rumore su tutto.
- **Warmup 5000 sembra migliorare (LPIPS 0.2887→0.2871) ma è tutto conteggio.** Il gradiente SR
  entra in `add_densification_stats` e fa densificare di più (+73k gaussiane). Interpolando la
  baseline pura al conteggio del run (1.458M): LPIPS ≈ **0.2861**, SSIM ≈ **0.7550** — cioè **meglio**
  del run col gradiente SR (0.2871 / 0.7537) a parità di gaussiane. Il punto 1.458M è bracketato da
  1.385M e 1.519M, interpolazione affidabile.
- **A iso-conteggio il gradiente SR piazza uguale o un filo peggio del gradiente puro.** Coerente con
  `experiments-count-vs-placement.md`: il muro è il conteggio, e questo canale non aggiunge
  piazzamento — sposta solo il budget, in modo meno efficiente.

## Verdetto: RULED OUT (peso 0.1, warmup 5000)

Il gradiente SR verso le gaussiane non è una leva di qualità: il suo unico effetto passa dalla
densify (conteggio), e per-gaussiana non batte il gradiente puro. Il contributo diretto sulla
geometria di refinement (warmup 15000) è nullo.

## Non testato (bassa priorità)

Peso maggiore (es. 0.3): stesso meccanismo (spinge il conteggio di più), prior basso che cambi la
conclusione sul piazzamento. Da riaprire solo con un'idea nuova su *come* far contare il gradiente
SR sul piazzamento e non sul solo conteggio.
