# PE (posizione 3D) e VE (view encoding) nel decoder implicito LIIF — RULED OUT (2026-08-09)

## Contesto

`cnn_model_v3.py` proponeva un PE 3D (unprojection di depth+camera in XYZ mondo, iniettato
nell'encoder) mai valutato dal vivo: `cnn_upscale` in `train.py` lo chiamava senza `invdepth`/
`camera`, quindi il ramo era sempre azzerato. Separatamente, `train.py` conteneva uno stub morto
(`model_forward`, righe ~866-883) per un "View Encoding" (VE) mai collegato: raggi per-pixel
camera→mondo, pensati come analogo della view-direction di NeRF.

Creato `cnn_models/LIIF_model_v2_VE.py` per testare entrambi sul ramo LIIF (LIIF_model_v2, no
unfolding), con ruoli distinti:

- **PE** (`unproject` + `_fourier_encode`): posizione 3D mondo, richiede depth, iniettata
  nell'**encoder** a risoluzione LR (stesso punto di superficie = stesso codice da ogni camera).
- **VE** (`compute_view_dirs`): direzione di vista unitaria camera→pixel, NON richiede depth,
  calcolata alla risoluzione di **query** (output) e data al **decoder** implicito accanto a
  `rel`/`cell`.

Flag di ablation sul modello: `model.use_pe`, `model.use_ve` (default entrambi `True`), per
attivare/disattivare un ramo senza toccare le chiamate in `train.py`.

## Verifica di correttezza geometrica (VE)

Script standalone (camera sintetica, nessun training) ha verificato:
- shape `(1,3,H,W)` — un vettore per pixel;
- norma unitaria su tutti i pixel;
- i raggi originano davvero dal centro camera (`camera_center = world_view_transform.inverse()[3,:3]`,
  stessa convenzione di `scene/cameras.py`): cos-similarity 1.000000 contro l'unprojection
  indipendente a depth=1;
- il pixel centrale coincide con l'asse ottico atteso (cos ≈ 0.9999).

Figura di verifica (ventaglio di raggi 3D dal centro camera, codificati a colore per riga/colonna
di pixel): `output_saved/view_dirs_check.png`.

**Conclusione:** nessun bug geometrico in VE. Il calo di metriche osservato è un problema di
segnale, non di implementazione.

## Risultati (scena bicycle, densify custom, 30k iter)

| Config | PSNR | SSIM | LPIPS | NG | Tempo |
|---|---|---|---|---|---|
| LIIF v2 baseline (no PE/VE), mlp_depth=1 | 26.1166 | 0.7539 | 0.2890 | 1,374,627 | 33:48 |
| LIIF v2 baseline (no PE/VE), mlp_depth=3 | 26.1791 | 0.7538 | 0.2890 | 1,394,822 | 37:13 |
| LIIF v2_VE, **VE only** (`use_pe=False`), mlp_depth=1 | 26.0464 | 0.7469 | 0.2921 | 1,378,151 | 35:37 |
| LIIF v2_VE, **PE+VE** (entrambi attivi), mlp_depth=1 | 25.8624 | 0.7434 | 0.2959 | 1,374,552 | 35:49 |

## Letture

- **La capacità del decoder non è il fattore limitante**: mlp_depth 1→3 senza PE/VE non cambia
  nulla (PSNR 26.12→26.18, LPIPS identico). Questo esclude l'ipotesi "il decoder era troppo
  piccolo per sfruttare i canali extra" — coerente con la stessa conclusione già acquisita per
  la CNN (vedi [experiments-lowres-training](experiments-lowres-training.md)).
- **Il trend è monotono e coerente su tutte le metriche**: baseline > VE only > PE+VE. Per
  differenza, il contributo marginale di PE sopra VE è ≈ −0.19 dB di PSNR, più del doppio del
  danno di VE da solo (−0.07 dB) — PE è il ramo più dannoso dei due.
- **Causa probabile per VE**: la direzione di vista varia in modo liscio e deterministico con la
  posa camera, ma il residuo da predire (errore di ricostruzione 3DGS) non è view-dependent in
  senso fisico in questo contesto — il decoder spende capacità a "spiegare via" un input non
  correlato col target, stesso meccanismo dei segnali fotometrici falliti (L1, HF-FFT).
- **Causa probabile per PE**: prima verifica dal vivo del meccanismo di `cnn_model_v3` con
  invdepth/camera reali (mai testato prima). Sospetto principale, mai confermato
  numericamente: `scene.cameras_extent` come normalizzazione satura molte XYZ al bordo
  `[-1,1]` (clamp secco in `unproject`), specialmente su sfondi estesi come bicycle — codice
  quasi costante su regioni di contenuto molto diverso, il che è l'opposto dell'obiettivo
  "stesso punto = stesso codice".

## Decisione

Non vale la pena un run dedicato a "PE only" isolato: la stima per differenza è già sufficiente
per la decisione (non per una tabella di tesi rigorosa, se mai servisse). **PE 3D e VE
archiviati come RULED OUT** nella stessa categoria dei segnali fotometrici falliti. Il file
`cnn_models/LIIF_model_v2_VE.py` resta nel repo per riproducibilità/riferimento, non è nel path
di training attivo (`train.py` importa `LIIF_model_v2` plain).
