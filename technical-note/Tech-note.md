# dmstar: Counting codons in deep mutational scanning

*Technical note by Jingcheng Wang. Processed through GPT-6.x*

We developed **dmstar**, a lightweight Python tool, for our deep mutational scanning (DMS) study. It is designed for experiments that sequence long coding regions directly, either in segments or as fragments. For each sample, dmstar produces a table of **codon counts at each position** in the reference sequence.

[Workflow](#workflow) · [Parallel processing](#parallel-processing) · [Downstream analysis](#downstream-analysis) · [Benchmarks](#benchmarks) · [References](#references)

![Sequencing reads from the input and selected DNA samples pass through dmstar separately before their variant frequencies are compared.](figure-1.png)

**Figure 1. Where dmstar fits in a DMS experiment.** The counts from the input and selected samples provide the basis for comparing variant frequencies. Statistical analysis and variant scoring take place downstream of dmstar.

## Workflow

dmstar processes reads in batches. Each stage passes its results directly to the next, avoiding intermediate files and reducing disk I/O. The template configuration uses batches of 60,000 read pairs.

| FASTQ input | Processing stages |
| --- | --- |
| Paired-end reads (`R1.fastq` and `R2.fastq`) | [Merge](#merge), [Align](#align), [Count](#count) |
| Single-end or pre-merged reads (`fastq_merged` mode) | [Align](#align), [Count](#count) |

<p align="center">
  <a href="figure-2.png"><img src="figure-2.png" width="480" alt="Paired reads enter at Merge. Single-end or pre-merged reads enter at Align. Each batch adds to the same count table until the last batch is complete."></a>
</p>

**Figure 2. Data flow through dmstar.** Both input paths lead to the same counting step. After the last batch, dmstar writes the codon count table and processing statistics.

### Merge

We developed the Merge stage for dmstar, drawing on the overlap search in fastp (Chen et al., 2018; Chen, 2023). For each read pair, dmstar examines the possible offsets and selects the longest overlap that meets the mismatch requirements.

| Parameter | Role in the overlap search |
| --- | --- |
| `ov_min_overlap` | Minimum overlap length. This limits the offsets considered. |
| `ov_max_mismatches_allowed` | Maximum number of internal mismatches. The default is `0`, so any internal mismatch disqualifies the pair. |
| `ov_edge_length_for_mismatches` | Length of the window at each end of the overlap where mismatches can be trimmed. |

The 3′ ends of Illumina reads tend to be less accurate (Hojer et al., 2026). A mismatch within an edge window does not by itself disqualify a pair. On each affected side, dmstar trims through the innermost mismatch and retains the interior of the overlap.

![Panel A shows the offsets tested for a read pair. Panel B shows how short overlaps, edge mismatches and internal mismatches affect the outcome.](figure-3.png)

**Figure 3. Overlap search and trimming.** **A.** Candidate offsets for the two reads. **B.** Five examples showing which pairs pass, which are rejected and where trimming occurs.

### Align

By default, dmstar uses minimap2 through its Python interface, `mappy`, to align each batch to the wild-type (WT) reference sequence (Li, 2018, 2021). It filters alignments by minimum aligned length. Alignments with insertions or deletions may show multiple codon changes and therefore be excluded at the Count stage. The modular design allows other aligners to replace minimap2.

### Count

We developed the Count stage to map each aligned fragment to the reading frame of the WT reference. The alignment provides the coordinates, and the reference start codon defines the reading frame.

dmstar excludes fragments with more than one non-WT codon. For each remaining fragment, every complete codon adds one count to the entry for that codon at its reference position.

![Four fragments aligned to the WT reading frame, with their corresponding count-table entries. The fourth fragment has changes in more than one codon and contributes no counts.](figure-4.png)

**Figure 4. How aligned fragments contribute to the count table.** The four examples distinguish complete codons from partial codons at fragment ends and show how the filter handles changes in more than one codon.

## Parallel processing

Merge and Count use multiple CPU cores by default. We implemented these stages in Numba (Lam et al., 2015) and also provided Numba CUDA versions for GPUs. The CPU and GPU versions produced identical outputs in our tests.

Align runs in a single thread. dmstar offers two ways to run work in parallel:

- **Several samples:** Run multiple instances of `main_workflow.py` independently or through the queue in the cross-platform Python graphical user interface (GUI).
- **One sample:** `main_workflow_blocks.py` splits the input into blocks and processes them in concurrent subprocesses.

## Downstream analysis

For experiments that compare selected samples with input across multiple replicates, the GUI can generate scripts to prepare the counts for downstream analysis.

- **Enrich2:** The scripts convert the count table into simulated lookup tables listing full-length variants for the *Barcoded Variant* pipeline (Rubin et al., 2018).
- **DiMSum and Rosace-AA:** Variant counts can be supplied to the STEAM module of DiMSum (Faure et al., 2020) or to Rosace-AA (Rao et al., 2024, 2026).

## Benchmarks

We compared dmstar with Dumpling using 67.8 million read pairs and a subset of 12 million pairs. The left and right columns in Figures 5 to 7 show the subset and the full dataset, respectively. It should be noted that we only benchmarked the default settings of Dumpling. It is possible to adjust its parameters to achieve less resource usage.

### Resource use across samples

![Elapsed time, peak memory and disk writes for one Dumpling instance and concurrent dmstar instances at the two dataset sizes.](figure-5.png)

**Figure 5. Processing multiple samples concurrently.** **A.** Elapsed time for one input as the number of BBMap threads in Dumpling varies. The dashed line shows dmstar at its default setting. **B.** Wall time, peak memory and file writes for concurrent dmstar instances compared with one Dumpling instance using 16 BBMap threads. We repeated each setting three times.

### Agreement between workflows

![Four scatterplots compare non-WT frequencies from dmstar on the horizontal axis with Dumpling on the vertical axis. The diagonal marks equal frequencies.](figure-6.png)

**Figure 6. Variant frequencies at each position.** The top row shows amino acid frequencies and the bottom row shows codon frequencies. Stop codons were not part of the DMS library design.

Each plot reports Pearson’s *r* and Spearman’s *ρ*, along with two measures of agreement:

- **Median D/d ratio:** The median of the Dumpling frequency divided by the dmstar frequency for each variant at its position.
- **Median |diff|:** The median absolute difference between the two frequencies, in percentage points (pp).

### Parallel processing within one sample

![Elapsed time and peak memory for a single input as the number of dmstar block workers or Dumpling BBMap threads increases. Dashed lines show the default dmstar run.](figure-7.png)

**Figure 7. Processing one sample with different levels of parallelism.** We varied the number of block workers in dmstar and the number of BBMap threads in Dumpling. The top row shows elapsed time and the bottom row shows peak memory. We repeated each setting three times.

## References

- Chen, S. (2023). Ultrafast one-pass FASTQ data preprocessing, quality control, and deduplication using fastp. *Imeta* 2(2): e107.
- Chen, S., Y. Zhou, Y. Chen and J. Gu (2018). fastp: an ultra-fast all-in-one FASTQ preprocessor. *Bioinformatics* 34(17): i884-i890.
- Faure, A. J., J. M. Schmiedel, P. Baeza-Centurion and B. Lehner (2020). DiMSum: an error model and pipeline for analyzing deep mutational scanning data and diagnosing common experimental pathologies. *Genome Biology* 21(1).
- Hojer, P., J. Alneberg, P. Lundin, T. Martin, J. Hauenstein, H. Fallmar, M. Lindell, C. Natanaelsson, S. Haggqvist, A. Ameur, J. Nordlund and R. Mansson Welinder (2026). Whole-genome sequencing with AVITI and NovaSeq X Plus reveals comparable performance with contextual biases. *NAR Genom Bioinform* 8(2): lqag053.
- Lam, S. K., A. Pitrou and S. Seibert (2015). Numba. *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC*: 1-6.
- Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics* 34(18): 3094-3100.
- Li, H. (2021). New strategies to improve minimap2 alignment accuracy. *Bioinformatics* 37(23): 4572-4574.
- Rao, J. Y., M. S. Wang, M. K. Howard, C. Macdonald, J. S. Fraser, W. Coyote-Maestas and H. Pimentel (2026). Rosace-AA: enhancing interpretation of deep mutational scanning data with amino acid substitution and position-specific insights. *Bioinformatics Advances* 6(1).
- Rao, J. Y., R. Q. Xin, C. Macdonald, M. K. Howard, G. O. Estevam, S. W. Yee, M. S. Wang, J. S. Fraser, W. Coyote-Maestas and H. Pimentel (2024). Rosace: a robust deep mutational scanning analysis framework employing position and mean-variance shrinkage. *Genome Biology* 25(1).
- Rubin, A. F., H. Gelman, N. Lucas, S. M. Bajjalieh, A. T. Papenfuss, T. P. Speed and D. M. Fowler (2018). A statistical framework for analyzing deep mutational scanning data (vol 18, 150, 2017). *Genome Biology* 19.
