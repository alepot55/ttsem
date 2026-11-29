# Notte del 29-30 nov 2026

Lavoro da solo, senza CLI e senza modelli (regole del messaggio delle 21:00 UTC). Ora UTC; Roma =
UTC+1. Fine alle 06:00 UTC (07:00 a Roma).

Decisioni reversibili prese da me:
- I commit vanno sul ramo `discovery-fp` (PR 13, bozza), non su `discovery`: `discovery` è il ramo
  della PR 12, che non si tocca, e la base della PR 13.
- Le prove Lean le scrivo io a mano e le giudica il giudice del repo (`fpbound.judge`: stessa
  compilazione, stesso controllo degli assiomi dei prover), in locale, senza modello.
- T2.2 (attention) e la variante del kernel: non ho tentato la prova oltre il piano. Stimo più di
  due ore ciascuna contro il tetto di 90 minuti per enunciato; il tempo va ai passi 3–9.
- T2.3a: ueE ≤ 1/128 al posto di 1/64 nell'enunciato nuovo (vedi la riga delle 22:36): è il prezzo
  per togliere ueE dall'ipotesi di profondità, ed è innocuo (il polinomiale ha ueE = 8,8·10⁻⁵).

| ora UTC | passo | cosa | esito | evidenza |
|---|---|---|---|---|
| 21:10 | – | inizio; enunciato inferiore di T2 compilato in 400 s | ok | `results/o2/FO-softmax-lower-statements.lean` |
| 21:22 | 1 | prova a mano dell'enunciato inferiore di T2 (ogni albero, blocchi di 2^D): la corsa che arrotonda tutto verso l'alto, il fattore di ogni elemento con la profondità del suo blocco, Jensen elemento per elemento (353 righe) | **dimostrato**: giudice del repo ok, assiomi propext, Classical.choice, Quot.sound | `results/o2/FO-softmax-lower-proof.lean`, `FO-softmax-lower-judge.json` |
| 21:52 | 1 | enunciato superiore di T2: la direzione dal basso (log Ẑ − log Z ≥ −B, ogni corsa, errori assoluti, limiti grezzi) scritta e compilata; la direzione dall'alto ancora `sorry` | parziale: metà dimostrata | `results/o2/FO-softmax-upper-partial.lean` (compila; il giudice non si applica finché resta il `sorry`) |
| 22:14 | 1 | prova a mano dell'enunciato superiore di T2 (|log Ẑ − log Z| ≤ u·G + u·D + (2u + ue)·PW + ue + resto, ogni albero, ogni corsa): direzione dal basso con un invariante per ogni costante c, direzione dall'alto con il peso W costruito con `Tree.eval` e il resto di ogni elemento diviso in parte di profondità, parte di G e prodotto (1.675 righe) | **dimostrato**: giudice del repo ok, assiomi propext, Classical.choice, Quot.sound, riverificato dal file salvato | `results/o2/FO-softmax-upper-proof.lean`, `FO-softmax-upper-judge.json` (il file `-partial` delle 21:52 resta come storia) |
| 22:36 | 2 | T2.3a: il teorema del kernel di T3 senza ueE nell'ipotesi di profondità, con ueE ≤ 1/128 al posto di 1/64 (il margine di 1/4 nella prova era pagato insieme a u; con ueE fino a 1/64 si supera di poco); prova di T3 modificata a mano | **dimostrato**: giudice ok, assiomi standard; ora copre 98 righe della scheda contro 63, il polinomiale a ogni n (prima solo n = 4.096); bound/oracolo sulle righe sink 1,15–1,39 | `results/o2/T23-kernel-noE-*`, `results/o2/T23-kernel-check.json`, `kfold.statement("kernel-noE")` |
| 22:36 | 2 | T2.3b: la variante con la somma riportata aggiunta una volta dopo la riduzione, enunciato con (D + 3·blocchi + k + 1)·u al posto di (D·blocchi + k + 2·blocchi + 1)·u | enunciato compilato e controllato (bound ≥ oracolo su 98 righe, sink 1,16–4,17); **non dimostrato**: obiettivo esatto = l'enunciato; via: un `kstepV_inv` con `fsum_bounds` su A e poi l'addizione, e l'esponente dell'invariante da B·D·v a (B + D)·v | `results/o2/T23-kernel-variant-statements.lean` |
| 22:36 | 2 | T2.3c (ueE pesato con la massa sulle posizioni polinomiali): non scritto: serve un modello con il flag di posizione per ogni punteggio (oggi KFold ha un solo ueE) | non fatto | – |
| 22:36 | 2 | T2.2: l'attention con un exp condiviso, primo ordine centrato e pesato per cammino (coefficiente 1) più un resto di secondo ordine largo | enunciato compilato e controllato su 162 corse (vale ovunque; primo ordine/oracolo 1,000–2,292 a 2⁻²⁴); **non dimostrato**: stima di varie ore (due somme accoppiate e una divisione) contro il tetto di 90 minuti; obiettivo esatto = l'enunciato | `results/o2/FO-attention-upper-statements.lean`, `FO-attention-check.json`, `discovery/firstorder_att.py` |
| 22:38 | 3 | le 16 volte sotto la soglia del piano (10⁻⁶ a 2⁻²⁴): ricostruiti i casi con le stesse estrazioni della validazione e misurato lo scarto a cinque unità, da 2⁻²⁴ a 2⁻⁴⁴ | **è sbagliata la soglia, non la verifica né l'oracolo**: in tutti i 36 casi (anche nei 16) lo scarto scala esattamente come u (pendenza 1,000 su 20 ordini binari), quindi è secondo ordine puro; la soglia chiede un coefficiente di secondo ordine relativo ≤ 16,8, mentre l'attention ha 17–45 (la divisione: termini incrociati numeratore·normalizzatore) e Welford 20–24 al livello 5, 255–552 al livello 100, 1.122–1.198 al livello 1000; la somma dei quadrati, l'algoritmo instabile, passa (coefficiente 2,3–2,8) perché il suo primo ordine è enorme: una soglia relativa penalizza proprio gli algoritmi stabili; test giusto: la pendenza (il limite), o una soglia ∝ u per un coefficiente dato | `results/o1/misses.json`, `discovery/misses.py` |
