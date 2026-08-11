# Il salto LPIPS di densify custom: conteggio o piazzamento? — bicycle, 30k iter (2026-08-11)

## Domanda

`densify vanilla` (gradiente 3DGS puro, reset on) fa LPIPS 0.2443 con 2.97M gaussiane;
`densify custom` (mio AND CNN-guidato, reset off) fa 0.2890 con 1.37M. Dove va lo 0.045 di LPIPS:
è opera delle +1.6M gaussiane (muro di conteggio) o del mio AND che piazza male le 1.37M
(problema di selezione)? Vedi baseline in `experiments-cluster-baseline-bicycle.md`.

## Fatto strutturale

Il verdetto è `vote_grad & (vote_res | vote_foot)` (vedi `experiments-cnn-guided-densify.md`): la
condizione necessaria è `vote_grad`, quindi l'insieme di densify dell'AND è un **sottoinsieme
stretto** di quello gradient-only del vanilla. L'AND può solo *togliere* candidati. Le ~1.6M
gaussiane mancanti sono quelle con `vote_grad` vero ma non confermate né dal residuo né dal
footprint. Domanda ridotta: erano load-bearing per l'LPIPS o ridondanti?

## Esperimento decisivo — selezione a conteggio confrontabile

Gradiente puro (`USE_CUSTOM_DENSIFY_AND_PRUNE = False`), reset off (`--opacity_reset_interval
31000`), soglia gradiente alzata (`--densify_grad_threshold 0.0004`) per atterrare vicino a 1.37M.
Unica variabile vs il mio AND: il criterio di selezione.

| Config @ budget | PSNR | SSIM | LPIPS | NG | Tempo |
|---|---|---|---|---|---|
| Mio AND @1.37M (reset off) | 26.1166 | 0.7539 | **0.2890** | 1,374,627 | 33:48 |
| Gradiente puro @1.47M (reset off) | 26.0321 | 0.7450 | **0.3041** | 1,468,888 | 32:29 |
| Mio AND @3.24M (reset off, `--densify_grad_threshold 0.0001`) | 26.2075 | 0.7782 | **0.2446** | 3,244,466 | 48:29 |
| Vanilla gradiente @2.97M (reset on) | 26.3940 | 0.7816 | 0.2443 | 2,971,358 | 47:24 |

## Conclusioni

1. **Lo 0.045 di LPIPS è un muro di CONTEGGIO, non piazzamento scarso.** A ~1.4M il gradiente puro
   fa *peggio* dell'AND (0.3041 vs 0.2890), pur con 100k gaussiane in più. Nessun criterio a quel
   budget si avvicina a 0.244 → le +1.6M gaussiane del vanilla sono load-bearing per l'alta
   frequenza, e la CNN band-limited non le può ricostruire dall'LR.
2. **L'AND CNN-guidato è validato: batte il gradiente puro a parità di budget** su tutte le
   metriche (PSNR +0.08, SSIM +0.009, LPIPS −0.015), con meno gaussiane. Non taglia soltanto,
   seleziona meglio.

**Meccanismo (con sfumatura onesta):** il gradiente puro senza opacity reset soffre perché il
reset è ciò che culla i floater; spento, il gradiente da solo tiene spazzatura. L'AND non ha
bisogno del reset — residuo CNN + footprint danno il segnale di "gaussiana inutile" che il reset
dava implicitamente. Quindi il vantaggio dell'AND è in parte piazzamento migliore, in parte
robustezza al reset-off (che nel regime a basso conteggio, dove il reset *deve* stare spento, è
esattamente ciò che serve).

## Controprova dal lato conteggio — CONFERMATA

AND spinto a 3.24M (`--densify_grad_threshold 0.0001`, reset off): LPIPS **0.2446 ≈ 0.2443** del
vanilla — recupero totale. Stesso criterio, più budget → il gap si chiude. Muro di conteggio
confermato dai due lati:
- dal basso: gradiente puro @1.4M non batte l'AND @1.4M → il piazzamento non è il problema;
- dall'alto: AND @3M raggiunge l'LPIPS vanilla → il conteggio è il problema.

**L'AND non soffoca l'alta frequenza**: dato il budget ci arriva.

Due dettagli:
1. **PSNR quasi fermo** da 1.37M a 3.24M (26.12 → 26.21, +0.09 dB) mentre LPIPS/SSIM volano
   (0.289→0.245, 0.754→0.778). Firma nota del low-res: aggiungere gaussiane recupera alta
   frequenza percettiva, non MSE. Il PSNR resta inchiodato → problema affine/esposizione (roadmap
   punto 3), non conteggio.
2. **Ad alto budget l'AND è a parità col vanilla, non meglio.** Il vantaggio dell'AND è nel regime
   a basso budget (dove batte il gradiente). Converge al vanilla salendo di conteggio. Coerente
   con l'inquadratura del progetto: l'AND domina dove serve — training efficiente a basso conteggio.

## Conclusione per la tesi

Il salto LPIPS di `densify custom` è **capacità rappresentativa a basso budget**, non un difetto
del segnale di selezione. Residuo LIIF + gradiente + radii sono già sfruttati bene (meglio del
gradiente puro a pari budget, uguali al vanilla ad alto budget). Non c'è margine da spremere sul
*criterio* di densify: per la curva qualità-vs-wall-clock la leva è il budget, non la fusione.
Chiudere lo 0.045 a basso budget richiederebbe una CNN che recuperi più dettaglio sub-LR (altro
filone), non un densify più furbo.
