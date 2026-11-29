# Notte del 29-30 nov 2026

Lavoro da solo, senza CLI e senza modelli (regole del messaggio delle 21:00 UTC). Ora UTC; Roma =
UTC+1. Fine alle 06:00 UTC (07:00 a Roma).

Decisioni reversibili prese da me:
- I commit vanno sul ramo `discovery-fp` (PR 13, bozza), non su `discovery`: `discovery` è il ramo
  della PR 12, che non si tocca, e la base della PR 13.
- Le prove Lean le scrivo io a mano e le giudica il giudice del repo (`fpbound.judge`: stessa
  compilazione, stesso controllo degli assiomi dei prover), in locale, senza modello.

| ora UTC | passo | cosa | esito | evidenza |
|---|---|---|---|---|
| 21:10 | – | inizio; enunciato inferiore di T2 compilato in 400 s | ok | `results/o2/FO-softmax-lower-statements.lean` |
| 21:22 | 1 | prova a mano dell'enunciato inferiore di T2 (ogni albero, blocchi di 2^D): la corsa che arrotonda tutto verso l'alto, il fattore di ogni elemento con la profondità del suo blocco, Jensen elemento per elemento (353 righe) | **dimostrato**: giudice del repo ok, assiomi propext, Classical.choice, Quot.sound | `results/o2/FO-softmax-lower-proof.lean`, `FO-softmax-lower-judge.json` |
| 21:52 | 1 | enunciato superiore di T2: la direzione dal basso (log Ẑ − log Z ≥ −B, ogni corsa, errori assoluti, limiti grezzi) scritta e compilata; la direzione dall'alto ancora `sorry` | parziale: metà dimostrata | `results/o2/FO-softmax-upper-partial.lean` (compila; il giudice non si applica finché resta il `sorry`) |
| 22:14 | 1 | prova a mano dell'enunciato superiore di T2 (|log Ẑ − log Z| ≤ u·G + u·D + (2u + ue)·PW + ue + resto, ogni albero, ogni corsa): direzione dal basso con un invariante per ogni costante c, direzione dall'alto con il peso W costruito con `Tree.eval` e il resto di ogni elemento diviso in parte di profondità, parte di G e prodotto (1.675 righe) | **dimostrato**: giudice del repo ok, assiomi propext, Classical.choice, Quot.sound, riverificato dal file salvato | `results/o2/FO-softmax-upper-proof.lean`, `FO-softmax-upper-judge.json` (il file `-partial` delle 21:52 resta come storia) |
