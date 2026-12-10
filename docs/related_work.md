<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Related-work audit and claim boundaries

**Status:** canonical review, 9 December 2026  
**Inputs:** `GPU_MPI Layout Models and Benchmarks.docx` and
`Minimal Distributed Layout Cost Models.docx`  
**Experiment plan:** [research_plan.md](research_plan.md)

The DOCX files are idea inventories, not submission-ready evidence. This review preserves their useful
research directions and supersedes claims that the cited sources do not support. Keep the original DOCX
files unchanged as archival inputs; make future paper claims against this document, primary sources, and
reproducible measurements.

## 1. What survives review

The strongest research direction is not a universal claim that simple models beat detailed models. It is a
specific compiler question: **can one request describe both ownership across ranks and physical layout
inside each rank, lower both correctly, and expose the communication cost of the local layout?** ICON-style
semi-structured stencils make that question concrete because indirect neighbor reads and halo packing share
arrays but favor different layouts.

The following ideas are worth retaining:

- Separate semantics-preserving layout propagation from candidate scoring.
- Count local requests and transfer bytes separately from network messages and wire bytes.
- Include conversion and redistribution costs when deciding whether a layout change amortizes.
- Use replayed connectivity for data-dependent accesses instead of pretending that they are affine.
- Treat precision as an experimental axis only after numerical validity is established.
- Build a benchmark around a communicated stencil, not around packing alone.

These are design principles, not novelty claims or performance results.

## 2. Findings that constrain the paper

| ID | DOCX claim or gap | Resolution required before submission |
| --- | --- | --- |
| R1 | A unified local-plus-distributed layout algebra is presented as the core novelty. | **Narrow.** Tensor Contraction Engine (TCE) work already optimizes layout–distribution pairs and prices permutation plus redistribution [1, 2]. DISTAL separately composes tensor formats, distributions, and communication schedules [3]. Claim the demonstrated compositional lowering and ICON communication case, not invention of joint layout and distribution. |
| R2 | “No existing benchmark suite or compiler algebra” covers the proposed combination. | **Remove the universal negative.** A finite DOCX survey cannot establish it. Replace it with a scoped comparison of concrete capabilities in the systems actually evaluated. |
| R3 | The “2-Stage Gate + Equivalent-Byte Model” and the hierarchical three-parameter model are described interchangeably, sometimes as if implemented. | **Do not describe either as current relayout.** The checked implementation in `src/relayout/search/cost.py` uses LogGP-style `L`, `o`, `g`, and `G`, outstanding-request concurrency, separate line/sector sizes, and saturated/per-core bandwidth. The two DOCX proposals also disagree over whether Roofline terms belong in the model. Evaluate any replacement against the existing model rather than silently renaming it. |
| R4 | Analytical stress tests and synthetic Monte Carlo trials are called quantitative validation. | **Relabel.** They are sanity checks of model behavior. Citation 8 in the GPU/MPI DOCX and citation 6 in the minimal-model DOCX resolve to `unknown_url`; they cannot serve as external evidence. Independent hardware measurements and held-out cases are required for validation claims. |
| R5 | ICON FP16 speedups are phrased as production-code evidence. | **Separate local microbenchmarks from ICON results.** The operational ICON GPU paper documents `(nproma, nlev, nblocks)` storage, horizontal GPU coalescing, and selective single-precision mixed precision [4]. It does not substantiate a blanket FP16 application claim. Publish such numbers only with the local kernel, input, compiler, hardware, tolerance, and reproducible artifact attached. |
| R6 | K1 is specified as a generic “6-neighbor unstructured halo exchange.” | **Replace with explicit connectivity.** ICON has distinct cell, edge, and vertex entities and different stencils. The benchmark must name each table, its logical source and destination entities, its cardinality, and the official source lines from which it was derived. “ICON-inspired” does not license a generic neighbor count. |
| R7 | Seven workloads are called “non-hideable.” | **Use “layout- and communication-sensitive,” then measure.** Shared memory cannot retroactively remove memory transactions, but tiling, caching, reordering, and asynchronous communication can change the winning implementation of every proposed kernel. Compare against the best available schedule instead of assuming that scheduling is fixed or ineffective. |
| R8 | DDTBench is treated only as a fixed-layout wire benchmark. | **Add the datatype-compilation lineage.** DDTBench measures application communication patterns and pack/unpack costs [5]; runtime-compiled MPI datatypes generate packing implementations and can express arbitrary permutations [6]. They do not provide relayout’s whole-program ownership-plus-layout request, but they are direct prior art for generated packing and local transposition through datatypes. |
| R9 | Six or seven analytical points are used to support rank-correlation claims. | **Do not report small, same-design rankings as general predictive accuracy.** Declare calibration and test cases in advance, use enough independently varying candidates, and evaluate on held-out connectivity, sizes, layouts, and hardware. Report confidence intervals and all points. |
| R10 | Datasheet granularity has “0% calibration error,” and one HBM/network ratio is presented as a generally sufficient model. | **Limit the statement.** A nominal sector or line size can be a documented constant while reuse, write handling, alignment, protocol selection, contention, and MPI staging remain measured effects. A ratio is a diagnostic, not a substitute for validation. Do not sum overlapped phases or infer achieved bandwidth from peak specifications. |
| R11 | Seven kernels and FP64-to-FP8 coverage are prerequisites for the next paper. | **Reverse the priority.** Complete one communicated, numerically checked ICON-like vertical slice first. Add kernels or precision only when they answer a distinct research question. Unsupported precision coverage weakens both correctness and scope. |
| R12 | Blog posts, source mirrors, slide decks, and empty or unknown references appear beside primary papers. | **Replace them for load-bearing claims.** Blogs and search summaries are discovery aids only. Citation 93 in the minimal-model DOCX is blank. Build the bibliography from publisher versions, official architecture manuals, and official source repositories, with DOI where available. |

## 3. Related work by capability, not by silo

### 3.1 Joint layout, distribution, and conversion

**TCE is mandatory prior art.** Lu et al. model operations from measured components, enumerate
layout–distribution pairs, and include local permutation and distributed redistribution [1]. The extended
journal version also selects library calls [2]. Relayout must explain what is different in representation,
supported rewrites, indirect scientific stencils, generated communication, and evaluated evidence.

Fortran D/HPF, PARADIGM, SUIF, and alignment–distribution graphs remain relevant for phase-level decisions,
alignment, redistribution, and amortization. Retain those references after a primary-source pass, but do not
use their age to imply that joint optimization is new. The useful comparison is which physical layout
operations and communication patterns each system can represent and lower.

### 3.2 Distributed tensor and sharding systems

DISTAL maps tensor modes onto hierarchical machine grids and supplies `distribute` and `communicate`
schedules over distributed tensor formats [3]. SpDISTAL extends this work to sparse tensor computations [7].
They therefore anticipate separation of placement, local format, and scheduled communication. Their scope
does not by itself establish support for relayout’s arbitrary index maps, SDFG rewriting, or ICON entity
connectivity; those are testable capability distinctions to demonstrate in relayout.

PartIR propagates sharding using semantics-preserving rules rather than embedding a cost heuristic in
propagation [8]. This supports the architectural decision to keep legal lowering independent of scoring.
It does **not** mean PartIR has no performance estimates or optional automatic search. Quote the complete
mechanism when citing it. Alpa, Shardy, Legion, and related systems belong in the same comparison only with
specific claims about local physical layout and communication generation, not generic “layout-blind” labels.

### 3.3 Local layout and operator optimization

CuTe, LEGO, ALT, SmartMem, and joint program/layout transformation work show that hierarchical index maps,
hardware-specific layouts, layout conversion, and joint loop/layout search are established ideas [9, 10].
Use them to position the expressiveness and correctness of relayout’s map composition. Do not claim that
permutation, padding, blocking, shuffling, or library alignment is individually novel.

A Trainium layout-selection preprint and hardware-characterization preprints in the DOCX remain **pending
primary verification**. Their future-dated identifiers are not evidence of correctness by themselves.
Before citing their conclusions, archive bibliographic metadata and quote the exact experiment that supports
the intended sentence.

### 3.4 Communication patterns, datatypes, and benchmarks

DDTBench provides application-derived communication patterns and separates packing costs from wire costs
[5]. MPI datatype runtime compilation shows that generated packing kernels and datatype-encoded local
transposes predate this work [6]. CommBench and OSU-style benchmarks provide useful transport and topology
baselines, but flat-buffer throughput is not enough to validate relayout. The ICON benchmark should therefore
report both:

1. the contiguous packed message as the transport baseline; and
2. the complete gather/pack, exchange, unpack, and consuming stencil path.

This comparison attributes performance to physical layout without confounding it with differences in logical
mathematics, decomposition, message payload, or MPI implementation.

### 3.5 Performance models

Postal/alpha–beta models, LogGP, max-rate communication models, Roofline variants, and communication lower
bounds answer different questions. Simplicity does not guarantee rank fidelity, and detail does not guarantee
accurate timing. Evaluate candidate models on the same candidates with:

- direction and ranking accuracy on held-out cases;
- top-1 selection regret against measured candidates;
- explicit conversion-amortization decisions;
- calibration cost and sensitivity; and
- failure cases, especially overlap, contention, protocol changes, and cache reuse.

The existing relayout implementation is the baseline model, not a straw-man “10-parameter hybrid.” Any new
equivalent-byte or three-parameter proposal must justify every removed or added term with measured selection
outcomes.

### 3.6 ICON as a source of patterns

The operational ICON GPU paper documents a horizontal decomposition, `(nproma, nlev, nblocks)` fields,
space-filling-curve enumeration, large GPU `nproma`, contiguous horizontal access, and GPU-to-GPU
communication [4]. The ICON tutorial and source repository specify domain decomposition, owned and halo
entities, `t_patch` connectivity, and `exchange_data` communication patterns [11, 12]. These sources define
benchmark structure; they do not validate a new layout or precision result.

The paper must distinguish three levels explicitly:

1. **ICON-derived:** data extracted from an identified ICON release and grid artifact.
2. **ICON-inspired:** synthetic entities, connectivity, and exchange shaped by documented ICON patterns.
3. **Unstructured control:** randomized or reordered connectivity used to test sensitivity.

Never report level 2 or 3 as a full ICON application result.

## 4. Defensible contribution framing

Use positive, demonstrable contributions rather than “first,” “no existing,” or “non-hideable” claims:

1. **Representation and lowering:** a request composes rank ownership with rank-local physical maps and
   lowers legal combinations without changing legacy behavior. Demonstrate this through API and numerical
   tests, including data-dependent communication.
2. **ICON-like communicated stencil artifact:** independent single-rank semantics define correctness; owned
   source cells/edges/vertices update ghost entries; a subsequent indirect stencil consumes them. Multiple
   vertical levels make layout affect both compute and packing.
3. **Measured local–distributed interaction:** controlled experiments show when local layout changes packing,
   communication, consuming-stencil, and total time, and whether one-time conversion amortizes.
4. **Optional model result:** only if held-out experiments support it, a small cost ledger improves layout
   selection over both naive byte counting and the existing relayout baseline.

The first three items are implementation and evaluation tasks, not claims of inevitable speedup. A robust
negative or regime-dependent result is more useful than an expected speedup copied from the DOCX files.

## 5. Citation ledger

Sources below were directly checked on 9 December 2026. Additional DOCX references remain candidates until
undergone the same claim-scoped check.

1. Q. Lu et al., “Empirical Performance-Model Driven Data Layout Optimization,” LCPC 2004, LNCS 3602,
   pp. 72–86, DOI [10.1007/11532378_7](https://doi.org/10.1007/11532378_7); author-hosted
   [full text](https://www.csc.lsu.edu/~gb/TCE/Publications/LayoutOpt-LCPC04.pdf).
2. Q. Lu et al., “Empirical performance model-driven data layout optimization and library call selection for
   tensor contraction expressions,” *JPDC* 72(3), 2012, pp. 338–352, DOI
   [10.1016/j.jpdc.2011.09.006](https://doi.org/10.1016/j.jpdc.2011.09.006).
3. R. Yadav, A. Aiken, and F. Kjolstad, “DISTAL: The Distributed Tensor Algebra Compiler,” PLDI 2022, DOI
   [10.1145/3519939.3523437](https://doi.org/10.1145/3519939.3523437);
   [full text](https://arxiv.org/abs/2203.08069).
4. X. Lapillonne et al., “Operational numerical weather prediction with ICON on GPUs (version 2024.10),”
   *GMD* 19, 755–772, 2026, DOI [10.5194/gmd-19-755-2026](https://doi.org/10.5194/gmd-19-755-2026),
   especially Sections 3.2 and 6.2.8.
5. T. Schneider, R. Gerstenberger, and T. Hoefler, “Micro-Applications for Communication Data Access Patterns
   and MPI Datatypes,” EuroMPI 2012; [author-hosted paper](https://htor.inf.ethz.ch/publications/img/mpi-ddt-benchmark.pdf)
   and [DDTBench page](https://htor.inf.ethz.ch/research/datatypes/ddtbench/).
6. T. Schneider, F. Kjolstad, and T. Hoefler, “MPI Datatype Processing using Runtime Compilation,” 2013;
   [author-hosted full text](https://htor.inf.ethz.ch/publications/img/schneider-rtcompmpiddt.pdf).
7. R. Yadav, A. Aiken, and F. Kjolstad, “SpDISTAL: Compiling Distributed Sparse Tensor Computations,” SC
   2022; [full text](https://arxiv.org/abs/2207.13901).
8. S. Alabed et al., “PartIR: Composing SPMD Partitioning Strategies for Machine Learning,”
   [arXiv:2401.11202](https://arxiv.org/abs/2401.11202), especially propagation and Appendix C.
9. A. M. Tavakkoli, C. E. Oancea, and M. Hall, “LEGO: A Layout Expression Language for Code Generation of
   Hierarchical Mapping,” [arXiv:2505.08091](https://arxiv.org/abs/2505.08091).
10. H. Wang et al., “ALT: Breaking the Wall between Data Layout and Loop Optimizations for Deep Learning
    Compilation,” EuroSys 2023, DOI [10.1145/3552326.3587440](https://doi.org/10.1145/3552326.3587440).
11. DWD and ICON partners, [ICON Model Tutorial 2025](https://www.dwd.de/EN/ourservices/nwp_icon_tutorial/pdf_volume/icon_tutorial2025_en.pdf?__blob=publicationFile&v=3),
    Sections 9.1 and 9.2.4.
12. ICON partners, [official ICON model repository](https://gitlab.dkrz.de/icon/icon-model); record the exact
    revision and source paths used for every connectivity and communication mapping.
13. SC27, [official technical-paper call](https://sc27.supercomputing.org/program/papers/) and
    [deadlines](https://sc27.supercomputing.org/all-dates-deadlines/).
