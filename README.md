# PepRACE

PepRACE (Retrieval-Augmented Convolutional Ensemble) predicts multiple activity
labels from peptide sequences. It combines position-aware CNN scoring, label
evidence from similar training peptides, and structured label-set decoding.
This repository accompanies the manuscript *PepRACE: Retrieval-Augmented
Convolutional Ensemble for Multilabel Peptide Function Annotation*.

## Setup

Use Python 3.13. Create an isolated environment and run the commands from the
repository root. Use the Python executable from your virtual environment.

    python -m venv .venv
    python -m pip install -r requirements.txt

On Windows, activate with .venv\Scripts\Activate.ps1. On Linux or macOS, activate
with source .venv/bin/activate. The archived runs used PyTorch 2.14.1 with CUDA
12.6. If using CUDA, install the corresponding PyTorch wheel for your platform.
The main replay reads stored predictions and does not need a GPU.

## Reproduce the paper results

### Benchmark tables and ablations

    python paper_extended/audit_cleaned_splits.py
    python paper_extended/build_results.py
    python paper_extended/replay_revision_diagnostics.py
    python paper_extended/compare_etfc_matched.py

The main replay checks archived reference metrics before reconstructing the
model comparisons and supplementary tables. The ablation replay uses held-out
predictions from the same checkpoints and applies common decoding rules.
Outputs are written to paper_extended and the corresponding run directories
under results. Use a separate checkout if you want to retain a byte-identical
copy of the archived files for comparison.

The primary benchmark uses the cleaned historical partition. The separate
sequence-group-disjoint partition uses connected components defined by
normalized Levenshtein similarity. Report sample Jaccard and exact label-set
match separately. Intermediate variants are kept where they support the
aggregate and supplementary comparisons.

### Re-evaluate released checkpoints

    python paper_extended/evaluate_grouped_revision.py
    python paper_extended/evaluate_grouped_ensemble.py evaluate
    python paper_extended/validate_external_assays.py
    python paper_extended/evaluate_external_dppip_detection.py
    python paper_extended/evaluate_walnut_lcms_prioritization.py
    python paper_extended/evaluate_additional_lcms_peptidomics.py
    python paper_extended/evaluate_dppiv_potency_head.py

The grouped scripts evaluate the stored CNNs and the MFTP TCN. The external
scripts use the historical checkpoints and training-only retrieval banks.
Checkpoint hash checks bind the external scoring scripts to the released
historical models. Small differences in continuous scores can occur across
hardware and PyTorch builds. Published source values are preserved in the
committed evidence files.

### Train the CNNs

The two CNN entry points use frozen split manifests and save new runs under
training_runs by default. Run the commands separately for seeds 42, 43, and 44,
with either original_clean or edit90_group_clean_population as the protocol.

    python train_readout_routing_cnn.py --datasets MFBP --protocol original_clean --variants single --seed 42
    python train_global_local_context_cnn.py --datasets MFTP --protocol original_clean --variants d4 --seed 42

The TCN training and fusion routines are in run_backbone_search.py for the
historical partition and paper_extended/evaluate_grouped_ensemble.py for the
group-disjoint partition. Their original pipelines use the paths under results.
Use a separate checkout with the corresponding output paths when rebuilding the
full ensembles from newly trained checkpoints.

### Comparator code

    python paper_extended/run_classical_baselines.py

The archived neural comparator predictions are included for replay. To retrain
the optional ESM-based comparators, install requirements-comparators.txt and
obtain [ESM-2 t12 35M](https://huggingface.co/facebook/esm2_t12_35M_UR50D) at
revision 6fbf070e65b0b7291e7bbcd451118c216cff79d8. Place it under
checkpoints/esm2_t12_35M_UR50D. The feature-extraction script expects that
directory to contain source.json with the model name and revision. Run
extract_esm.py to build the frozen features and
paper_extended/run_published_architecture_adapters.py to fit the local
iMFP-LG-style and CELA-MFP-style heads.

For the CELA-MFP loss implementation, place the upstream
[CELA-MFP](https://github.com/WeiLab-Biology/CELA-MFP) sources under
vendor/cela_public. To retrain ETFC, place the upstream
[ETFC](https://github.com/xialab-ahu/ETFC) sources under vendor/etfc_public and run
paper_extended/run_etfc_matched.py. Inspect
results/MFTP/etfc_matched_seed42/protocol.json for the source-file hashes used in
the paper. Pep2Net's original model code is under vendor/pep2net. Its retraining
entry point is train_pep2net_comparison.py and uses the same pretrained ESM-2
snapshot. The primary PepRACE pipeline does not require pretrained embeddings.

### Figures

Install requirements-figures.txt for the plotting scripts. For example:

    mkdir outputs
    python paper_extended/plot_expanded_results.py
    python paper_extended/plot_label_diagnostics.py
    python paper_extended/plot_lcms_prioritization.py --output outputs/Figure9
    python paper_extended/plot_lcms_hit_structures.py --output outputs/Figure10
    python paper_extended/plot_lcms_hit_structures.py --output outputs/Figure11 --remaining

Scripts that export other analyses are under paper_extended. Figure export can
run without the optional layout-audit tooling. If that tooling is available,
set PEPRACE_FIGURE_AUDIT_DIR to its scripts directory to run the additional
alignment checks.

## Data and third-party sources

- The original MFBP and MFTP data files were obtained from the
  [iMFP-LG repository](https://github.com/chen-bioinfo/iMFP-LG/tree/master/data).
  The four inputs and the upstream MIT license are in vendor/imfp. The split
  manifests and prediction archives under results identify the cleaned records
  and the held-out partitions used in this work.
- The Pep2Net implementation in vendor/pep2net comes from the
  [Pep2Net repository](https://github.com/xiaoyao00a/Pep2Net).
  Its upstream license is included.
- External assay CSVs in paper_extended contain the records transcribed for
  this evaluation. Consult the source studies for the assay definitions and
  full data. See the [pufferfish](https://doi.org/10.3389/fphar.2026.1966425),
  [tomato](https://doi.org/10.1016/j.afres.2026.102432),
  [walnut](https://doi.org/10.1016/j.crfs.2024.100893),
  [synthetic tripeptide](https://doi.org/10.1021/acsomega.3c05571),
  [duckweed](https://doi.org/10.3390/foods15224125),
  [tilapia](https://doi.org/10.3390/molecules26010136), and
  [Tartary buckwheat](https://doi.org/10.1111/1750-3841.17525) studies.
  Scores and ranks for the analyzed panels are included next to their inputs.

## Citation

Please cite the PepRACE manuscript and the original dataset and comparator
publications as appropriate. See [CITATION.cff](CITATION.cff) for manuscript
metadata.
