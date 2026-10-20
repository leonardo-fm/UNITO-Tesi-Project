# CLAUDE.md

Thesis fork of 3D Gaussian Splatting. Everything base-3DGS (`scene/`, `gaussian_renderer/`,
`arguments/`, `submodules/`, etc.) is near-identical to upstream — out of scope unless told
otherwise. `train.py` is the exception: it is heavily modified and is the active workspace.

**Non è super-resolution.** L'obiettivo è il training 3DGS efficiente a bassa risoluzione:
renderizzare a risoluzione ridotta e recuperare il full-res con una CNN specializzata sulla
scena, usando la GT full-res solo come supervisione. Dettagli, stato e motivazione in
[knowledge/project-overview.md](knowledge/project-overview.md).

## Questo file è solo un indice

I contenuti sono in `knowledge/`, divisi per tipo. Leggere solo il file pertinente al task in
corso, non tutta la cartella.

### Contesto e stato del progetto
- [knowledge/project-overview.md](knowledge/project-overview.md) — inquadratura, obiettivo,
  stato consolidato (punto Pareto vs 3DGS full-res)
- [knowledge/roadmap.md](knowledge/roadmap.md) — prossimi passi in ordine di priorità

### Esperimenti (risultati acquisiti, non ripetere senza nuova idea)
- [knowledge/experiments-cnn-guided-densify.md](knowledge/experiments-cnn-guided-densify.md) —
  densify guidata dal residuo CNN, ricetta funzionante + segnali falliti
- [knowledge/experiments-lowres-training.md](knowledge/experiments-lowres-training.md) —
  soglie di densify a bassa risoluzione, limiti della CNN, costo, opacity reset, RULED OUT
- [knowledge/experiments-pe-ve-liif.md](knowledge/experiments-pe-ve-liif.md) — PE 3D e View
  Encoding nel decoder LIIF, RULED OUT (2026-08-09)
- [knowledge/experiments-liif-capacity.md](knowledge/experiments-liif-capacity.md) — encoder
  hidden vs decoder MLP nella LIIF, il collo di bottiglia è l'encoder, 32/2/32 candidato Pareto
  (2026-08-10)
- [knowledge/experiments-cluster-baseline-bicycle.md](knowledge/experiments-cluster-baseline-bicycle.md) —
  numeri di riferimento su hardware reale (cluster UNITO), scena bicycle
- [knowledge/experiments-size-prune-decouple.md](knowledge/experiments-size-prune-decouple.md) —
  prune per dimensione sganciato da opacity_reset_interval, reset+densify-CNN non esplode ma
  peggiora LPIPS, size-prune da solo (reset off) neutro → punto 6 RULED OUT (2026-08-11)
- [knowledge/experiments-count-vs-placement.md](knowledge/experiments-count-vs-placement.md) —
  il salto LPIPS di densify custom è muro di CONTEGGIO non piazzamento; l'AND CNN-guidato batte
  il gradiente puro a parità di budget (2026-08-11)
- [knowledge/experiments-affine-diagnostic.md](knowledge/experiments-affine-diagnostic.md) —
  diagnostico affine per-canale render→GT; su bicycle il tetto PSNR è strutturale (affine +0.42
  dB), scena difficile ancora da girare (2026-08-11)
- [knowledge/experiments-render-grad-to-gaussians.md](knowledge/experiments-render-grad-to-gaussians.md) —
  gradiente SR (CNN) che risale alle gaussiane (no detach, peso+warmup); a iso-conteggio non batte
  il gradiente puro, effetto solo via densify → RULED OUT (2026-08-12)
- [knowledge/experiments-optionA-detach-vs-nodetach.md](knowledge/experiments-optionA-detach-vs-nodetach.md) —
  campagna completa 9 scene detach vs no-detach (loss unica end-to-end): la scelta dipende dalla
  scena, regola "#gaussiane ≷ ~2M" (geometria buona → no-detach, difficile → detach); separa 9/9
  (2026-10-13)
- [knowledge/experiments-baseline-analytic.md](knowledge/experiments-baseline-analytic.md) —
  baseline analitiche pure nearest + Lanczos, 9 scene × x2/x4 (36 run): Lanczos batte nearest ovunque
  (max +1.8 dB, salto grosso su LPIPS), Lanczos ≈ bicubica; gerarchia nearest < bicubica ≈ Lanczos <
  CNN < nativo (2026-10-14)

### Architettura del codice
- [knowledge/architecture-train.md](knowledge/architecture-train.md) — `train.py`: switch
  principali, path densify, sprechi noti, artefatti legacy
- [knowledge/architecture-cnn-models.md](knowledge/architecture-cnn-models.md) — tabella
  varianti in `cnn_models/` (famiglia CNN + famiglia LIIF)

### Metodo e regole sempre valide
- [knowledge/method-and-scope.md](knowledge/method-and-scope.md) — metodo sperimentale da
  rispettare (una variabile alla volta, baseline bicubica sempre), cosa è fuori scope, nota
  legale sulla licenza (non-commerciale)

## Quando aggiungere un nuovo esperimento

Creare un nuovo file in `knowledge/experiments-<nome>.md`, non allungare questo indice né gli
altri file. Aggiungere una riga di link qui sopra nella sezione "Esperimenti".
