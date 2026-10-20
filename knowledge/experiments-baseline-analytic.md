# Baseline analitiche pure — nearest + Lanczos, 9 scene (2026-10-14)

**Domanda.** Completare le baseline della famiglia NON-appresa (famiglia 2) con i due estremi
dell'upscale analitico — nearest (box, estremo inferiore) e Lanczos (kernel alto) — per inquadrare
il bicubico già in tabella e misurare quanto la CNN deve battere per giustificarsi.

**Setup.** Flag `--upscale {cnn,bicubic,nearest,lanczos}` in `train.py`: quando `!= cnn` non si crea
alcun modello/ottimizzatore CNN, le gaussiane si allenano **solo a bassa risoluzione** e in eval il
render viene upscalato analiticamente (funzioni `upscale_nearest`/`upscale_lanczos`/`upscale_bicubical`
in `train.py`). Mip-NeRF360, 9 scene × {x2=images_4, x4=images_2} = **36 run**, 30k iter, snapshot
7k/15k/30k, metriche allineate 3dgs-original (PSNR/SSIM 3DGS, LPIPS lpipsPyTorch *2-1, FPS warm-up3+100).
Bicubico pure escluso di proposito (riferimento già esistente nelle tabelle multi-scena). Campagna
auto-partita 2026-10-13 ~21:45 via watcher detached dopo il batch SRCNN; conclusa **2026-10-14 07:45,
36/36 rc=0, nessun errore**. Dati completi (7k/15k/30k) e tabelle FINALI @30k in
`experiments/baseline_analytic/RESULTS_baselines.md` e `risultati_finali.md` (sez. "Baseline analitiche
pure"). Segue [feedback async](../../) — lanciata detached, risultati persistiti su file.

## Esito (PSNR @30k, TEST)

Lanczos **batte nearest su tutte e 9 le scene, a entrambe le scale, su tutte le metriche**. Guadagno
PSNR dipendente dalla scena: piccolo su outdoor "difficili" (geometria fitta), grande su indoor
strutturati.

| scena | x2 near | x2 lan | Δ x2 | x4 near | x4 lan | Δ x4 |
|---|---|---|---|---|---|---|
| bicycle  | 23.26 | 24.01 | +0.75 | 22.26 | 22.93 | +0.67 |
| bonsai   | 28.48 | 30.25 | **+1.77** | 27.56 | 29.34 | **+1.78** |
| counter  | 26.20 | 27.47 | +1.27 | 26.25 | 27.36 | +1.12 |
| flowers  | 21.04 | 21.42 | +0.37 | 20.21 | 20.82 | +0.61 |
| garden   | 24.46 | 25.37 | +0.91 | 23.33 | 24.02 | +0.69 |
| kitchen  | 26.46 | 27.99 | +1.53 | 25.86 | 27.28 | +1.42 |
| room     | 28.26 | 29.88 | +1.62 | 28.32 | 29.48 | +1.15 |
| stump    | 25.00 | 25.98 | +0.98 | 24.52 | 25.31 | +0.79 |
| treehill | 22.32 | 22.58 | +0.26 | 21.96 | 22.42 | +0.46 |

Il salto più vistoso è su **LPIPS** (fino a −0.14, es. bonsai x2 0.303→0.192): nearest è penalizzato
dai bordi a blocchi, che LPIPS pesa molto. SSIM concorda sempre col segno. NG quasi identico tra i due
metodi (l'upscale è solo in eval, non tocca la geometria → A/B pulito).

## Costo

L'upscale Lanczos è **CPU-only** (round-trip PIL) → FPS molto più bassi (~16–60 vs ~85–290 di nearest,
fino a ~10×). È però **qualità-neutro rispetto al metodo**: il collo FPS è implementativo, non intrinseco
al kernel. nearest resta l'estremo veloce-ma-brutto.

## Takeaway per la tesi

Gerarchia complessiva confermata trasversalmente: **nearest < bicubica ≈ Lanczos < CNN < 3DGS nativo**.
Lanczos ≈ bicubica (nessun vantaggio dell'uno sull'altro tra gli analitici di qualità), quindi la
baseline-da-battere per la CNN resta sostanzialmente il bicubico: questi due run fissano l'estremo
inferiore (nearest) e confermano che gli analitici "buoni" sono equivalenti. Coerente con
[geometry-is-bottleneck](experiments-cluster-baseline-bicycle.md): nessun upscale analitico recupera il
gap verso il render nativo.
