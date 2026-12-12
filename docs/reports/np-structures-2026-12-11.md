# Which NP structures did Direct and v13 choose?

Across 97 masked natural-product queries, historical v13 scored .76548 and Direct .51214. **On all 54 queries where v13 earned higher reciprocal rank, Direct’s first structure had the correct elemental formula.** Its first choice came from the catalogue on 52.

The correct structure survived in Direct’s candidate list on 46 of these wins. On 33 it already led the generated structures. On 24 the wrong first structure could be converted to the measured drawing by moving one end of a single bond. Those counts overlap on 15 queries.

Automatically promoting a generated candidate with such a move corrected 19 masked NP answers and displaced 23 correct NP catalogue answers. The next comparison needs to ask which structure better explains the measured spectrum. It should include examples where the catalogue leader is correct.

The [audit](../experiments/2026-12-11_discovery_np-structures.md) covers all queries and checks the archived evaluator keys against the shared chemistry cache. The historical decision weights saw these development labels. These are examples of error mechanisms, with no independent estimate of leaderboard gain.

## Literal examples

The ranks below locate the **correct evaluator key**. Each SMILES is taken directly from the archive. The examples are the smallest measured drawings in selected error classes, with query number breaking ties.

### A hydroxyl group on the wrong ring carbon

Query 489 · C7H6O3 · v13 rank 1 · Direct rank 2

- **Answer and v13 first** `O=C(O)c1ccc(O)cc1`
- **Direct first** `C1=CC=C(C(=C1)C(=O)O)O`

The carboxyl and hydroxyl groups are adjacent in the catalogue leader. They are opposite in the answer. Direct already ranked the answer first among generated structures.

### The wrong oxygen is methylated

Query 1831 · C10H8O4 · v13 rank 1 · Direct rank 3

- **Answer and v13 first** `COc1cc2ccc(=O)oc2cc1O`
- **Direct first** `COC1=C(C=C2C=CC(=O)OC2=C1)O`

The two adjacent oxygens exchange which one carries the methyl group. Direct retained the correct key as its best generated structure.

### An open chain versus a closed ring

Query 435 · C15H12O4 · v13 rank 1 · Direct rank 4

- **Answer and v13 first** `O=C(C=Cc1ccc(O)cc1)c1ccc(O)cc1O`
- **Direct first** `C1C(OC2=C(C1=O)C=CC(=C2)O)C3=CC=C(C=C3)O`

Direct chose a cyclic ether. The answer contains an open enone and another free hydroxyl. This requires a change in bond order as well as connectivity. It also led among Direct’s generated structures.

### Chlorine on a different aromatic carbon

Query 2099 · C11H11ClO5 · v13 rank 1 · Direct rank 4

- **Answer** `COc1cc2c(c(O)c1Cl)C(=O)OC(C)C2O`
- **v13 first** `COc1cc2c(c(O)c1Cl)C(=O)O[C@H](C)[C@@H]2O`
- **Direct first** `C[C@@H]1[C@H](C2=C(C(=CC(=C2Cl)OC)O)C(=O)O1)O`

Moving chlorine two bonds along the ring gives the measured drawing after ignoring stereochemistry. Direct ranked the correct key third even within generated structures. Fixing only the catalogue preference leaves two generated competitors ahead.

### The correct ketone was filtered out

Query 302 · C15H12N2O2 · v13 rank 1 · Direct filtered

- **Answer and v13 first** `NC(=O)N1c2ccccc2CC(=O)c2ccccc21`
- **Direct first** `C1=CC=C2C(=C1)C3C(O3)C4=CC=CC=C4N2C(=O)N`

Direct chose the three-membered oxygen ring. The ketone existed in the search results but failed to make Direct’s shortlist. Reranking this shortlist alone cannot restore it.

### The needed connectivity was missing

Query 2432 · C19H35N3O5 · v13 rank 1 · Direct unreached

- **Answer and v13 first** `CCCCCC(CC(=O)NO)C(=O)NC(C(=O)N1CCCC1CO)C(C)C`
- **Direct first** `CCCCCC(CN(C=O)O)C(=O)NC(C(C)C)C(=O)N1CCCC1CO`

The fragment written as `CN(C=O)O` in Direct appears as `CC(=O)NO` in the answer. One bridge relocation can account for this change, but the correct key is absent from primary search and writer offers.

### The same wrong first answer

Query 2418 · C10H13N5O3 · v13 rank 2 · Direct rank 3

- **Answer** `CC1OC(n2cnc3c(N)ncnc32)C(O)C1O`
- **Both first** `C1C(C(OC1N2C=NC3=C(N=CN=C32)N)CO)O`

The two systems place a hydroxyl on the same wrong site. The gain comes from the next rank, even though the catalogue leader survives both decisions.

### A spelling change that earns full credit

Query 1659 · C10H9N5O · v13 rank 1 · Direct rank 1

- **Answer and v13 first** `c1coc(CNc2ncnc3nc[nH]c23)c1`
- **Direct first** `c1coc(CNc2ncnc3[nH]cnc23)c1`

The proton is drawn on a different nitrogen. The evaluator gives both the same key. The Morgan radius-two Tanimoto similarity of the stored drawings is only .659, so a fingerprint cutoff alone could reject an equivalent answer.
