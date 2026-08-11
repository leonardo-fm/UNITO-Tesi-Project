# Capacità LIIF: encoder hidden vs decoder MLP — scena bicycle, densify custom, 30k iter (2026-08-10)

## Contesto

`experiments-pe-ve-liif.md` aveva già mostrato che variare `mlp_depth` del decoder implicito
(1→3) non cambia nulla. Restava aperto se la capacità in generale non contasse, o se contasse
solo in una parte specifica del modello. Qui si separano due assi: **hidden dim del corpo
encoder** (lavora a risoluzione LR) e **mlp_layer/mlp_hidden del decoder implicito** (per-query).

## Risultati

| Config (encoder / mlp_layer / mlp_hidden) | PSNR | SSIM | LPIPS | NG | Tempo |
|---|---|---|---|---|---|
| 64 / 1 / 64 (base) | 26.1166 | 0.7539 | 0.2890 | 1,374,627 | 33:48 |
| 64 / 3 / 64 | 26.1791 | 0.7538 | 0.2890 | 1,394,822 | 37:13 |
| 8 / 1 / 8 | 25.8621 | 0.7399 | 0.3002 | 1,380,933 | 20:31 |
| 64 / 1 / 8 | 25.9905 | 0.7479 | 0.2918 | 1,384,229 | 31:10 |
| 8 / 1 / 64 | 25.8733 | 0.7419 | 0.2952 | 1,412,011 | 23:34 |
| 16 / 2 / 16 | 25.9700 | 0.7445 | 0.2954 | 1,394,612 | 22:10 |
| 32 / 2 / 32 | 26.0687 | 0.7499 | 0.2901 | 1,386,463 | 26:03 |
| 128 / 1 / 128 | 26.1725 | 0.7543 | 0.2888 | 1,351,061 | 53:11 |

## Letture

- **Il decoder da solo non conta** (già noto): 64/1/64 → 64/3/64 è flat (PSNR 26.12→26.18, LPIPS
  identico).
- **Il collo di bottiglia di capacità, quando esiste, è nel corpo/encoder, non nel decoder.**
  Confronto diretto a budget di parametri scambiato: 64/1/8 (encoder largo, decoder affamato)
  PSNR 25.9905 contro 8/1/64 (encoder affamato, decoder largo) PSNR 25.8733. Affamare l'encoder
  costa quasi quanto affamare entrambi (8/1/8: 25.8621) — il decoder largo in 8/1/64 non recupera
  quasi nulla.
- **Scalando encoder+decoder insieme (8→16→32→64) si ottiene una curva di saturazione che
  converge al base senza mai superarlo**: 25.8621 → 25.9700 → 26.0687 → 26.1166. Rendimenti
  fortemente decrescenti — coerente con "il vero limite è il segnale disponibile, non la
  capacità" (vedi `experiments-lowres-training.md`), ma solo *sopra* una soglia minima di encoder
  width. Sotto quella soglia la capacità è davvero limitante (da cui la vicinanza di 8/1/8 alla
  bicubica).
- **Il tempo scala con l'hidden dim dell'encoder, non col decoder**: 8/1/8 e 8/1/64 sono i più
  veloci (20:31, 23:34) nonostante mlp_hidden molto diverso; 64/1/8 resta lento (31:10) nonostante
  decoder minimo. Coerente col cost model in `experiments-lowres-training.md` (il corpo lavora
  tutto a risoluzione LR, solo l'upscale finale è a piena risoluzione).
- **128/1/128 conferma la saturazione oltre 64**: raddoppiare la capacità (encoder e decoder
  insieme) rispetto al base porta PSNR 26.1725 contro 26.1166 — un +0.056 dB nel rumore, SSIM e
  LPIPS praticamente identici — a fronte di +57% di tempo (53:11 contro 33:48). È persino peggio
  di 64/3/64 (26.1791 in 37:13, decoder più profondo ma stesso encoder), che ottiene un PSNR pari
  o superiore con molto meno tempo. Il base a hidden=64 non è un punto scelto a caso: è già il
  ginocchio della curva, oltre non c'è nulla da guadagnare.

## Rilevanza per la tesi

**32/2/32 è un candidato concreto per la curva qualità-vs-wall-clock** (vedi
`project-overview.md`, "punto Pareto"): recupera l'81% del gap PSNR verso il base (26.0687 vs
26.1166) in 26:03 contro 33:48 (−23% di tempo per −0.05 dB) — sposta il punto Pareto verso
sinistra quasi gratis.

## Decisione

Confermato empiricamente (128/1/128): non serve esplorare oltre 64, il base satura già — anzi
peggiora il tempo senza guadagno reale di qualità. Se si vuole un punto sulla curva
qualità-vs-wall-clock più leggero del base, **32/2/32** resta la scelta più efficiente osservata
finora.
