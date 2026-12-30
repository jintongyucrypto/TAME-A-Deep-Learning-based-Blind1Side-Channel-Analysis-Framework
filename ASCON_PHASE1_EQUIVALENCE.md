# Ascon Phase 1: Key Equivalence and Guessing Entropy

This note clarifies an identifiability limit of the Ascon theoretical distribution used in Phase 1. Under the stated model, it can identify an equivalence class of candidate key bytes, but cannot guarantee unique recovery of the key byte.

## Theoretical distribution

The released [Phase 1 implementation](src/Phase_1_create_hypothetical_model_distribution.py) enumerates every pair of 8-bit inputs $(m_1,m_2)$ for each candidate key byte $k$. For target byte index 0 it uses $IV_0=\texttt{0x80}$ and constructs

$$
H_k(a,b,c)=\Pr\bigl(\operatorname{HW}(m_1)=a,\operatorname{HW}(m_2)=b,\operatorname{HW}(y)=c\mid k\bigr),
$$

where the probability is over the uniformly enumerated input pairs and

$$
y=m_1\oplus m_2\oplus(IV_0\mathbin{\&}k)\oplus(m_2\mathbin{\&}k)\oplus k.
$$

All values are 8-bit. Equivalently, $y=m_1\oplus(m_2\mathbin{\&}\neg k)\oplus(k\mathbin{\&}\neg IV_0)$, with complements restricted to 8 bits.

## Equivalence classes

Permuting the seven bit positions where $IV_0$ is zero preserves the Hamming weights of $m_1$, $m_2$, and $y$, as well as the uniform enumeration. Thus, candidates with the same most significant bit and the same Hamming weight in the lower seven bits have identical theoretical distributions. Exhaustive enumeration confirms that these are exactly the classes for this target byte:

$$
k\sim k'\quad\Longleftrightarrow\quad
(k\mathbin{\&}\texttt{0x80})=(k'\mathbin{\&}\texttt{0x80})
\quad\text{and}\quad
\operatorname{HW}(k\mathbin{\&}\texttt{0x7F})
=\operatorname{HW}(k'\mathbin{\&}\texttt{0x7F}).
$$

The 256 candidate bytes therefore yield only $2\times8=16$ distinct theoretical distributions. In the fixed-key Ascon experiment, the target byte at index 0 is 0x85. Its most significant bit is 1 and its lower seven bits have Hamming weight 2, giving an equivalence class of $\binom{7}{2}=21$ candidates: 0x85 and 20 others. These candidates have exactly equal distributions, even after enumerating all $256^2$ input pairs.

The following self-contained check compares integer histograms and reproduces the counts:

    import numpy as np

    hw = np.array([x.bit_count() for x in range(256)], dtype=np.uint16)
    m1 = np.arange(256, dtype=np.uint16)[:, None]
    m2 = np.arange(256, dtype=np.uint16)[None, :]
    histograms = []
    for k in range(256):
        y = m1 ^ m2 ^ (0x80 & k) ^ (m2 & k) ^ k
        index = 81 * hw[m1] + 9 * hw[m2] + hw[y]
        histograms.append(np.bincount(index.ravel(), minlength=9**3))
    histograms = np.stack(histograms)
    equivalent = np.flatnonzero(np.all(histograms == histograms[0x85], axis=1))
    print(len(np.unique(histograms, axis=0)), len(equivalent))  # 16 21

## Interpretation of the Ascon GE results

For the paper's Ascon GE results, a candidate in the correct key's equivalence class is counted as successful. The reported Ascon GE should therefore be read as recovery of the correct **equivalence class**, not proof that the model uniquely identifies the byte 0x85.

The currently released [CNN Ascon script](DL-BSCA_DTCR+CNN_Ascon.py) and [TAME Ascon script](DL-BSCA_DTCR+TAME_Ascon.py) instead sort all 256 candidate scores and compute the position of the exact correct_key using np.where(tmp_idx == correct_key). This expression does not implement equivalence-class-aware GE. Their saved GE arrays should therefore be distinguished from the paper's class-aware interpretation unless that interpretation is applied in separate evaluation or post-processing. Ordering members of one class cannot be justified by this theoretical model alone.

This limit applies to the stated three-Hamming-weight observation model and uniform input enumeration. Additional observations or input information may distinguish candidates that are equivalent here.
