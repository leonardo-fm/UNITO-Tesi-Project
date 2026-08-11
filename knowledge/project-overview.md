# Inquadratura del progetto

**Non è super-resolution.** L'obiettivo è il **training 3DGS efficiente a bassa risoluzione**:
addestrare le Gaussiane renderizzando a risoluzione ridotta (meno pixel rasterizzati = meno
tempo e memoria) e recuperare il full-res con una piccola CNN specializzata sulla scena. La GT a
piena risoluzione esiste e serve solo come supervisione — la CNN ne ha bisogno.

Quindi la domanda non è "quale segnale aggiunge risoluzione?" (nessuno: le Gaussiane sono
band-limited, tutto il dettaglio sotto la risoluzione LR è allucinato dalla GT) ma
**"cosa condiziona il render LR perché sia più recuperabile?"**.

## Stato consolidato (2026-07-21)

A 7k iterazioni, immagini fino a 800x800, su più dataset:

> la CNN è **uguale o migliore della bicubica**, **sempre peggiore del 3DGS vanilla full-res**,
> ma **più veloce e con meno Gaussiane**.

**È un punto Pareto, non una vittoria.** Va riportato come "arrivo a −X dB in 1/3 del tempo".
La tabella giusta per la tesi è *3DGS full-res (costo X) vs 3DGS low-res + CNN (costo ~X/4)*,
e la figura giusta è una **curva qualità-vs-wall-clock**, non un PSNR a iterazioni uguali.

Vedi [experiments-cluster-baseline-bicycle](experiments-cluster-baseline-bicycle.md) per i numeri
di riferimento su hardware reale (cluster UNITO).
