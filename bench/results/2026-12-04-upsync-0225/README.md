# Daily a tre schede allineato a upstream v0.2.25 (04/12/2026)

Ramo `lab/upsync-v0.2.25`: `lab/routed-peer` (Daily 4c 9a610f59 + HC_FAST + ROUTED_STREAM=2) unito a v0.2.25. Compilato sì, provato sì,
installato nel Daily no. 3080 Ti principale, 2080 Ti e 3060 server di esperti (`confronta.py`, due avvii a braccio in ordine a specchio,
temperatura 0). Riserva della 3060 a 4500 MiB solo nel banco: vedi sotto.

| | Daily attuale | Allineato | Allineato + HC_FAST + ROUTED_STREAM=2 | idem, 3080 Ti quasi ferma |
|---|---|---|---|---|
| Scrittura in chat (mediana), t/s | 110 | 110 | 113 | 111 |
| Primo token, turni da 1000-1800 token nuovi | 3,95 s | 3,30 s | 3,27 s | 3,34 s |
| Primo token, prompt nuovo da 7K | 9,5 s | 11,8 s | 11,2 s | 11,3 s |
| Lettura 4K / 32K, t/s | 1000 / 1498 | 932 / 1405 | 936 / 1429 | 932 / 1420 |
| Scrittura 4K / 32K, t/s | 108 / 105 | 104 / 108 | 109 / 114 | 110 / 116 |

- Parita': hc_fast 3072 casi, mmvq_il, quantize_il, peer_fused (2080 Ti, 3060, pacco misto, due server), ep_split: 0 differenze.
- Upstream ha tolto i kernel MMQ di llama.cpp dalla 0.2.16: la lettura del prompt gira sui kernel suoi e `STRATA_PEER2_PREFILL` non lavora
  piu' (si spegne da solo). Il pezzo di lettura scende da 7680 a 6144 token, sotto la soglia di 6656 dei kernel a flusso.
- `STRATA_SWITCH_POINT=0` (un avvio) peggiora: 4,2 s nei turni, 1256 t/s a 32K. Scartata.
- 3080 Ti quasi ferma = `--adapt-swaps 1 --peer-adapt-swaps 96`: un solo scambio per giro, la 2080 Ti ruota come prima. Velocita' pari
  entro il rumore. `--adapt-swaps 0` spegnerebbe anche la 2080 Ti.
- Scelte del merge: `SA_CHAIN` lascia il posto a `chain_extend` di upstream (solo pipeline a due finestre, che il Daily non usa); la scheda
  principale usa i kernel degli esperti di upstream, il server persistente tiene i suoi corpi.

## Senza la 3060 (due schede)

Stessi due motori con `CUDA_VISIBLE_DEVICES=0,2` e `--peer-device 1`, due avvii a braccio. La 3060 fa solo lo schermo.

| | Daily attuale | Allineato + HC_FAST + ROUTED_STREAM=2 |
|---|---|---|
| Scrittura in chat, t/s (con tre schede) | 96 (110) | 105 (113) |
| Scrittura 4K / 32K, t/s | 98 / 104 | 101 / 107 |
| Primo token, turni da 1000-1800 token nuovi | 4,1 s | 3,27 s |
| Lettura 4K / 32K, t/s | 1005 / 1514 | 937 / 1413 |

## Da sapere

Il secondo server sulla 3060 non si apre quando i programmi sullo schermo occupano molta VRAM: `PeerExperts::open` calcola lo spazio con
`cudaMemGetInfo`, che sotto WDDM non vede gli altri processi. Succede anche col Daily attuale (il 2 dicembre si era aperto, il 3 no).

## Non provato

Immagini, chat parallele, contesti oltre 32K, uso lungo con cambi di argomento. Il registro delle impostazioni di upstream non e' aggiornato
con le nostre variabili.
