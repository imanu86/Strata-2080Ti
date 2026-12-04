# Il secondo server di esperti segue il carico della scheda (`STRATA_PEER2_ELASTIC=1`)

Con `--peer-device A,B` il secondo server (da noi la 3060, che disegna anche lo schermo) decideva la sua dimensione una volta sola, con
la VRAM vista dal solo processo del motore. Con programmi pesanti aperti chiedeva troppo e non si apriva. Con questa variabile la sua
cache cresce e si restringe mentre il motore lavora. Spenta (default) non cambia nulla.

- Il piano: gli esperti in ordine di frequenza, fino a quanti ne ammette `--peer-reserve-mib`. È il tetto, uguale a prima.
- Si restringe quando la VRAM libera di tutta la scheda (NVML, programmi compresi) scende sotto `STRATA_PEER2_ELASTIC_RESERVE_MIB`
  (default 600): escono i meno usati, che tornano a girare dalla RAM. Lo fa tra due richieste, durante la lettura di un prompt e tra una
  finestra di scrittura e l'altra.
- Ricresce solo tra due richieste, a pezzi da 64 MiB, dopo 5 secondi di spazio stabile. Se deve restringersi subito dopo, aspetta di più.
- Sotto i 16 esperti non scende.

Limiti: una sola chat (non con `--batch`), non con `STRATA_PEER2_ADAPT=1`. Gli esperti della coda devono avere la copia in RAM. Tra il
momento in cui un programma prende la VRAM e il restringimento passa fino a un quarto di secondo: in quel tempo è Windows a spostare memoria.

## Provato il 04/12/2026 (3060, schermo, Chrome, Antigravity e Godot aperti)

Configurazione del Daily (riserva 3000), che senza la variabile in quelle condizioni non apriva il secondo server. Dati e script in
`bench/results/2026-12-04-peer2-elastico/`.

| Momento | Esperti sulla 3060 | Scrittura |
|---|---|---|
| Avvio e riposo | 4552-4739 (7,5-7,8 GiB) | 104-108 t/s |
| Godot sale da 0 a 3,1 GB | da 4552 a 2942 | 99 t/s |
| Altri 6,5 GB occupati mentre scrive, legge un prompt da 18K e sta fermo | 1895 | 100-102 t/s |
| Programmi chiusi, entro 60 s | 4483 | 111 t/s |

Nessun errore e nessuna richiesta fallita. La prova e' breve (10 minuti). Nella prima prova due corse hanno scritto a
56-58 t/s mentre un altro programma teneva occupata la scheda (probabilmente Godot, non registrato in quel momento). A riposo restano liberi circa 1,5 GB, piu' dei 600 chiesti:
il conto usa il valore piu' basso tra quello della scheda e quello che Windows concede al processo.
