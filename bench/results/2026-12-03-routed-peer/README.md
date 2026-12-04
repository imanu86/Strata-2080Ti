# STRATA_PREFILL_ROUTED_STREAM=2 e STRATA_HC_FAST=1 sul Daily a tre schede (03/12/2026)

Ramo `lab/routed-peer` (base: Daily 4c, 9a610f59), compilato con `compila.cmd`. Stessa configurazione del Daily, stesso binario,
switch spenti o accesi, bracci in ordine a specchio, due caricamenti del motore per braccio (`confronta.py`). Temperatura 0,
ragionamento spento. **Correzione del 04/12: in tutte queste corse il secondo server (3060) non si era
aperto per mancanza di VRAM, quindi le schede al lavoro erano due, non tre.** La 3060 disegnava anche lo schermo (Antigravity e Chrome aperti): i tempi di scrittura hanno rumore.

## ROUTED_STREAM=2: la rilettura dei turni

Chat a 10 turni, testo vero (codice e documenti). Primo token, media dei 7 turni con almeno 1024 token nuovi (1073-1801):

| | Primo token |
|---|---|
| spento | 3,85 s |
| acceso | 3,06 s (**-20%**) |

- I 2 turni sotto i 1024 token (821 e 982) non cambiano: lo switch lavora solo da 1024 in su.
- Prompt nuovo da 4K: 4049 -> 3750 ms (-7%, 20 corse a braccio). Da 32K: 1491-1516 -> 1552-1561 t/s.
- Con la diagnostica: 6396 copie su 9829 in un turno da 1066 token, 3433 evitate.
- Scrittura: pari (13 coppie a testo identico, rapporto dei tempi 1,001).
- Testi: 10 turni su 10 uguali a una corsa spenta. Due corse spente tra loro ne hanno 1 su 10: il motore non e' ripetibile da un
  avvio all'altro, quindi i testi uguali sono un buon segno e quelli diversi non dimostrano un difetto.

## HC_FAST=1: la scrittura

- `hc_fast_parity --check` sulla 3080 Ti: 3072 casi, 0 differenze. Kernel 23-32% piu' veloci (`bench_hcf.txt`).
- Sul modello: circa -2% di tempo di scrittura a testo identico (rapporti 0,977 e 0,983). Le mediane per avvio hanno un rumore piu'
  grande del guadagno.

## Non provato

Immagini, chat parallele, contesti oltre 32K, uso lungo. Il primo server di esperti copia ancora tutta la sua parte.
