# Giorno del 30 nov 2026

Il registro della giornata (ora UTC; Roma = UTC+1), dopo `NOTTE.md`. Regole del messaggio del
mattino, dove differiscono da quelle della notte:
- Il CLI è tornato su un account con crediti e senza Fable 5.2. Il modello è il più forte che
  l'account offre, `claude-opus-5-5`, per proponenti, prover e ablazione; è un parametro
  (`DISCOVERY_MODEL`, default `claude-opus-5-5`) ed è scritto in ogni record accanto alla spesa.
  Nessun tetto: la spesa si registra (`python -m discovery.spend`) e basta.
- T0: le corse del 29 con Fable 5.2 non sono il confronto. Il riferimento è il braccio `base` rifatto
  con il modello nuovo, e le conclusioni di T0 valgono per quel modello (scritto in ogni record,
  campo `reference`).
- Il ramo resta `discovery-fp`; PR 12 e 13 come sono; nessun merge.
- `final2B` (T2.2) e T2.3c ai prover, poi il teorema del kernel pesato per la massa di ogni blocco,
  con gli enunciati scritti e controllati sui dati prima del lancio. Il test di pendenza 1 al posto
  della soglia 10⁻⁶, dichiarato come scelta fatta dopo aver visto i dati; il test di D + 3 con
  parametri diversi da FA4. T3 aspetta il prossimo prompt; la grammatica v3 resta ferma (contiene i
  termini delle forme chiuse della notte: sarebbe un controllo positivo, non una prova di scoperta).

Decisioni reversibili prese da me:
- T0 gira con 8 lavori in parallelo (uno per obiettivo e condizione, le tre corse di ciascuno in
  fila; i semi di ogni corsa non cambiano). Il primo lancio aveva il timeout dello strumento a 10
  minuti: ho fermato l'involucro dopo un minuto, ma il processo dell'ablazione è andato avanti da
  solo fino alla fine; non ho lanciato una seconda copia.
- I prover ricevono materiale di partenza, dichiarato nei loro record: per `final2B` la prova a mano
  della notte, completa tranne `final2B`, come file di partenza; per T2.3c e per il kernel pesato la
  prova a mano di kernel-tightm come riferimento da adattare.

| ora UTC | cosa | esito | evidenza |
|---|---|---|---|
| 05:18 | chiamata di prova con `claude-opus-5-5`, lo stesso lanciatore delle corse | risponde «ok», 0,022 $, nessun rifiuto; il CLI ora è su un account enterprise, non quello personale dell'app | `results/o0/transcripts/preflight.jsonl.gz` |
| 05:20 | il modello diventa un parametro | `DISCOVERY_MODEL` (default `claude-opus-5-5`); `ablate` ha `--model` e `--workers`, scrive il modello e la nota sul riferimento in ogni record, il riassunto porta la prima `check` di ogni corsa; `spend.json` ha la spesa per modello; 26 test della notte passati | commit 52b0152 |
| 05:21–05:25 | T0: `python -m discovery.ablate --all --runs 3 --workers 8`, 24 corse con `claude-opus-5-5` | **fatto**, 4,35 $. Softmax: `base` e `shuffled` scrivono G (`W11top`) nella prima `check` in 3 corse su 3; `notable` (senza tabella né `check`) lo scrive nei candidati (11 su 12); `blind` mai nella prima `check`, nei candidati 9 su 12. Attention: la forma centrata (`X1top1out` e `V11out`) nella prima `check` di `base` 3 su 3 e di `shuffled` 2 su 3; `notable` la scrive senza dati (11 candidati su 12); `blind` mai (0 su 12). Per questo modello G e la forma centrata vengono da ciò che il modello sa, non dalla tabella | `results/o0/*-*-*.json`, `results/o0/summary.json` |
| 05:26 | spesa registrata | 438,56 $ in tutto (limite inferiore), di cui `claude-opus-5-5` 4,35 $ (T0) e `claude-fable-5-2` 339,92 $ (fino al 29) | `results/m6/spend.json` |
| 05:27–05:39 | workflow in background: ricerca casuale con seme di `final2B` (salvata in un file) e tre progetti del teorema del kernel pesato per la massa | **fallito**: i quattro agenti non hanno raggiunto l'API (ENOTFOUND, rete giù per circa 12 minuti); nessun file scritto. Alle 05:39 DNS e API rispondono; rilanciato con lo stesso script (aggiornata solo la riga sull'ablazione, finita) | `wf_03b63b6e-980` |
| 05:40 | nota sul commit 48f952d | il suo messaggio dice «(.35)»: la shell ha mangiato «$4»; la cifra giusta è 4,35 $ (qui e in `spend.json`). Il commit è già spinto: non lo riscrivo | — |
| 05:45 | lanciatore dei prover | `prove_parallel` accetta materiale di partenza (un `FPProofs.lean` iniziale, che deve stare nella cornice dell'enunciato; file accanto; un'aggiunta al prompt) e lo dichiara nel record (`starting_material`, con l'impronta sha256 dei file). `discovery/proverjobs.py`: `t22` (T2.2, il file iniziale è la prova a mano della notte, completa tranne `final2B`) e `t23c` (`kernel-poly`, con la prova a mano di kernel-tightm accanto come riferimento). 4 test nuovi (nessuno chiama il CLI o Lean), 30 con quelli della notte: passati | `discovery/proverjobs.py`, `discovery/tests/test_day.py` |
| 05:46 | T2.3c ai prover: `python -m discovery.proverjobs --job t23c`, 3 tentativi con `claude-opus-5-5`, 400 turni e 3 ore ciascuno, enunciato già controllato sui dati (`T23-kernel-check.json`: sopra l'oracolo su tutte le 196 righe con le ipotesi) | in corso | `results/p1/prompts/T23c-kernel-poly-agent.txt` |
| 05:53 | T1: il test di pendenza 1 al posto della soglia 10⁻⁶, **scelta fatta dopo aver visto i dati** (i 16 casi mancati della notte). Ragione: lo scarto diretto/oracolo − 1 è di secondo ordine e cala come u; una soglia fissa a un solo u chiede al secondo ordine di essere piccolo rispetto al primo, il limite no. Il test: la pendenza ai minimi quadrati di log₂\|diretto/oracolo − 1\| contro log₂ u, su u = 2⁻²⁴, 2⁻²⁹, 2⁻³⁴, 2⁻³⁹, 2⁻⁴⁴, entro 0,05 da 1 (tolleranza e unità fissate anch'esse dopo i dati) | **43 casi su 43 passano** (pendenze 0,9999–1,0014); gli scarti a 2⁻²⁴ e 2⁻⁴⁴ sono quelli di `validation.json` su ogni caso; i 16 casi che mancano la vecchia soglia restano nel rapporto con i due verdetti | `discovery/t1slope.py`, `results/o1/slope.json`, `EVALUATION.md` |
| 05:53 | D + 3 con parametri diversi da FA4: blocchi di 96 sommati a coppie (non `fadd_reduce`); l'albero del kernel (97 foglie) e quello della variante (96) hanno entrambi profondità 7, quindi l'ipotesi della variante conta 10 per blocco e quella del kernel 9 | portata: 20.971 blocchi contro 23.301 a u = 2⁻²⁴ (81 contro 90 a 2⁻¹⁶; a FA4 9.986 per entrambi). A u = 2⁻¹⁶, righe di 81–91 blocchi, tre famiglie, τ₂ = 0 e 8: la corsa che raggiunge l'oracolo (secondo ordine incluso) sta sotto il limite dimostrato della variante su tutte le 24 righe, anche sulle 18 fuori dalla sua ipotesi (12 dove vale solo quella del kernel): su queste corse D + 3 costa solo portata, come un margine della prova. Una corsa per riga, non il caso peggiore | `discovery/vdepth.py`, `results/o2/T23-variant-depth.json` |
