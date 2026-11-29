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
