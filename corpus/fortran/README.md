CloudSC loop nests in Fortran (plain variants of `cloudsc_loopnests/*.f90` and `LLMR/llmr.f90`).
Each kernel evaluates ordering the column dimension `KLON` against the species and level dimensions
(for example `ZSOLQB(KLON, NCLDQS, NCLDQI)`).
