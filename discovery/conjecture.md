# The gap conjecture (given from outside)

From the plan of 28 Nov 2026 written by the person who set the task (section 3, "Prossimo passo:
il teorema del gap"), copied verbatim. It is the origin of the conjecture and of the functional
G; it is recorded as a hypothesis given from outside, not as a proposal of the model. This text,
and no other text of the session's author, enters the prompts of the prover for the gap theorem
(`gaprun.py`).

---

**Congettura (mia, da registrare come ipotesi data dall'esterno, non come proposta del
modello).** Per il softmax online con stato `(m, d)`, ogni blocking e ogni albero di merge:

```
|log Ẑ − log Z|  ≤  u·G(x)·(1 + piccolo)  +  (D + 2d + c)·u  +  (d + 1)·ue  +  termini di underflow
G(x) = Σ p_i (max − x_i) = H(p) − (log Z − max)  ≤  H(p)  ≤  ln n
```

Nessun R, nessun fattore d davanti al termine dei dati. Perché: l'errore della sottrazione
`fl(a − b)` è al più `u·|a − b|` nell'esponente; lungo il cammino foglia-radice di un
elemento i riferimenti crescono (si riscala sempre al massimo), quindi gli scarti
telescopano a `max − x_i`, e pesati con `p_i` danno G. Gli elementi lontani dal massimo
hanno errore grande e peso nullo. Conseguenze: accuratezza indipendente dal range dei
logit, limitata dall'entropia della distribuzione di attention (per n = 4096 al più 8,3 u
dal termine dei dati); spiega perché lo stato a un campo dipende da M e `(m, d)` no.

**Con riferimento in ritardo.** Se il riferimento usato dista dal massimo corrente al più Λ,
il termine dei dati diventa `u·(G + 2Λ)`: Λ = τ per il loop di FA4, Λ ≤ τρ per un albero.
Il costo della soglia è additivo, circa `2uτ`, non `2^τ·u`.
