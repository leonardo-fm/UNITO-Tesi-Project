# Baseline cluster UNITO — scena bicycle 1235820

Valori di riferimento ottenuti sul cluster di calcolo di UNITO (prima volta con accesso a
grandezze reali, non più test locali/ridotti). Scena standard di partenza per i confronti:
**bicycle 1235820**, comando base `python3 train.py -s [path] --eval`, 30k iterazioni.

Usare questi valori come riferimento per ogni nuovo esperimento sulla stessa scena/config a 30k
iter. Non ri-eseguire questi run per confronto, salvo sospetto di regressione o modifica a
`train.py`/densify/CNN che li invalidi.

| Config | PSNR | SSIM | LPIPS | N. Gaussiane | Tempo |
|---|---|---|---|---|---|
| 3DGS vanilla | 26.8806 | 0.8128 | 0.2241 | 3,835,253 | 56:26 |
| LIIF, x2, densify vanilla, no patch, no resolution range | 26.3940 | 0.7816 | 0.2443 | 2,971,358 | 47:24 |
| CNN (al posto di LIIF), stesse condizioni | 26.4641 | 0.7849 | 0.2443 | 2,942,830 | 38:17 |
| Bicubica, stesse condizioni | 25.8331 | 0.7446 | 0.2661 | 2,996,380 | 25:55 |
| LIIF, x2, densify custom (`--opacity_reset_interval 31000`) | 26.1166 | 0.7539 | 0.2890 | 1,374,627 | 33:48 |
| CNN, x2, densify custom | 26.1518 | 0.7555 | 0.2922 | 1,372,017 | 28:16 |
| Bicubica, densify custom | 25.5720 | 0.7206 | 0.3094 | 1,130,306 | 15:00 |
| CNN(?)/LIIF, patch 0.75, densify custom | 25.8374 | 0.7245 | 0.3288 | 1,154,957 | 29:22 |

Note sui comandi:
- Densify custom lanciato con `python3 train.py -s ../../shared/merlino/images_4 --eval --opacity_reset_interval 31000` (disattiva opacity reset, vedi nota in [experiments-lowres-training](experiments-lowres-training.md) su size_threshold).
- Riga "patch 0.75": stesso setup densify custom ma con `patch_size`/`patch_offset` attivi a 0.75 invece di inerti (default 1.0 nel resto della tabella).
- Valutazione solo rispetto a x2, senza resolution range nel riarrangiamento gaussiane.

Vedi anche [experiments-pe-ve-liif](experiments-pe-ve-liif.md) per gli esperimenti successivi
(PE/VE) che usano lo stesso setup densify custom come baseline di confronto.
