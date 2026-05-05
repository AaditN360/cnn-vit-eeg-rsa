# Comparing CNN, Brain-Inspired CNN, and Vision Transformer Alignment with Human EEG

This project asks whether different families of deep vision models — a standard CNN (ResNet50), a contrastive vision transformer (CLIP ViT-B/32), and a brain-inspired CNN (CORnet-S) — produce internal representations that align with human EEG responses to natural object images. The analysis uses representational similarity analysis (RSA) on the THINGS-EEG1 dataset, compares 9 model layers (3 per architecture) across 1,522 object concepts, and applies bootstrap confidence intervals, a subject-level noise ceiling, and cluster-based permutation testing for proper inference.

**Key finding:** CLIP ViT-B/32's earliest transformer block aligns most strongly with EEG responses at 100-200 ms (Spearman ρ = 0.107, 95% CI [0.082, 0.132]), exceeding all layers of ResNet50 and CORnet-S. ResNet50's early and middle layers show no significant alignment with EEG at any post-stimulus timepoint, while CLIP and CORnet-S layers all reach significance. This suggests contrastive image-text pretraining produces brain-aligned representations earlier in the network than supervised classification or explicit ventral-stream modeling.

## Repository structure

```
neural_rep_project/
├── notebooks/                            # Pipeline (run in order)
│   ├── 01_load_eeg_rdm.ipynb            # Load THINGS-EEG1 group RDM, slice to peak window
│   ├── 02_extract_cnn_features.ipynb    # ResNet50 + CLIP + CORnet-S feature extraction
│   ├── 03_rsa.ipynb                     # Single-window RSA per layer
│   ├── 04_timecourse_and_noise_ceiling.ipynb  # Time-resolved RSA across 275 timepoints
│   ├── 05_bootstrap_ci.ipynb            # 1000-iteration bootstrap CIs over concepts
│   ├── 06_subject_level_noise_ceiling.ipynb  # Per-subject RDMs and noise ceiling band
│   ├── 07_mini_rdm_example.ipynb        # Category-structure analysis (animals vs tools)
│   ├── 08_permutation_clusters.ipynb    # Cluster-based permutation testing
│   └── 09_subject_level_inference.ipynb # Subject-level t-tests (see notes below)
├── results/                              # CSVs and figures
├── data/                                 # gitignored — see Data section
├── environment.yml                       # Conda environment spec
└── README.md
```

## Data

Data are not committed to this repository (size and licensing). To reproduce:

1. **THINGS-EEG1 EEG data and group RDMs** — download from OpenNeuro accession ds003825. Use DataLad or the AWS S3 mirror at `s3://openneuro.org/ds003825/`. Place in `data/ds003825/`.
2. **Subject-level EEGLAB files** — from the same OpenNeuro accession at `derivatives/eeglab/`. Required only for the noise ceiling computation in notebook 06.
3. **THINGSplus copyright-free images** — download `images_THINGSplus-CC0.zip` from the THINGS OSF project (osf.io/jum2f). Unzip into `data/things-plus/object_images_CC0/`. Also fetch `concepts-metadata_things.tsv` for the concept list.

## Setup

The project uses a conda environment with Python 3.11.

```bash
git clone https://github.com/YOUR_USERNAME/cnn-vit-eeg-rsa.git
cd cnn-vit-eeg-rsa
conda env create -f environment.yml
conda activate neural_rep
```

CORnet-S is installed via pip from the original repo:

```bash
pip install git+https://github.com/dicarlolab/CORnet
```

If you hit an OpenMP error on macOS, set `KMP_DUPLICATE_LIB_OK=TRUE` before running notebooks (this is also done at the top of notebook 02).

## How to run the pipeline

The notebooks are designed to run sequentially. Each one consumes outputs from the previous and writes intermediate results into `data/derived/` or final outputs into `results/`.

Open Jupyter in VS Code or your preferred environment, select the `neural_rep` kernel, and run notebooks in order:

1. **`01_load_eeg_rdm.ipynb`** — loads the precomputed group-average EEG RDM, slices to the 100–200 ms peak window, and selects 1,522 concepts that have available images. Saves `eeg_rdm.npy` and `concept_list.csv`.
2. **`02_extract_cnn_features.ipynb`** — extracts activations from 3 layers each of ResNet50, CLIP ViT-B/32, and CORnet-S for the 1,522 concept images. Builds 9 model RDMs and saves them to `cnn_rdms.npz`. Runtime ~30 minutes on Apple M3.
3. **`03_rsa.ipynb`** — computes Spearman correlation between each model RDM and the peak-window EEG RDM. Produces a single bar plot of alignment per layer.
4. **`04_timecourse_and_noise_ceiling.ipynb`** — computes RSA at each of the 275 EEG timepoints, plus a quick split-half temporal noise ceiling estimate.
5. **`05_bootstrap_ci.ipynb`** — 1,000-iteration bootstrap over concepts to estimate 95% CIs on each layer's alignment.
6. **`06_subject_level_noise_ceiling.ipynb`** — builds per-subject RDMs from raw EEGLAB files, computes upper and lower noise ceiling bounds. ~6–8 hours overnight at 1,522 concepts.
7. **`07_mini_rdm_example.ipynb`** — illustrates what RSA actually measures using a mini 4-concept example, then computes within- and between-category dissimilarity for animals (n=19) vs tools (n=15) across all model layers.
8. **`08_permutation_clusters.ipynb`** — cluster-based permutation testing for the time-resolved RSA. 1,000 permutations of concept labels, post-stimulus restricted, identifies significant clusters with multiple-comparison correction.
9. **`09_subject_level_inference.ipynb`** — *attempted* per-subject t-tests across the 49 subjects. **This analysis did not produce reliable results** at the 1,522-concept scale because per-subject RDMs are too noisy when averaged over only ~12 trials per concept. The notebook is included for transparency; see Discussion in the paper for context.

## Outputs

Final figures and tables in `results/`:

- `rsa_by_layer_with_ceiling.png` — headline plot, alignment with bootstrap CIs and noise ceiling band
- `rsa_timecourse_significance.png` — time-resolved RSA with significant clusters marked
- `category_comparison.png` — within- vs between-category dissimilarity across EEG and model layers
- `rsa_bootstrap.csv` — bootstrap statistics per layer
- `permutation_clusters.csv` — significant cluster windows from permutation testing
- `noise_ceiling_proper.csv` — subject-level ceiling bounds

## Methods summary

For full methods see the accompanying paper. Briefly:

- **Dataset**: THINGS-EEG1 (Grootswagers et al. 2022), 49 subjects, 22,248 image presentations across 1,854 concepts in rapid serial visual presentation. Analysis uses 1,522 concepts with available copyright-free THINGSplus images.
- **Models**: ResNet50 (torchvision, ImageNet weights), CLIP ViT-B/32 (OpenAI CLIP), CORnet-S (DiCarlo Lab). Three layers per model spanning early/middle/late depth.
- **RDMs**: 1 - Pearson correlation between activation vectors (model RDMs) or precomputed in the dataset (EEG RDM).
- **Alignment**: Spearman correlation between lower-triangle entries of model and EEG RDMs.
- **Inference**: 1,000 bootstrap iterations over concepts (CIs); subject-level RDMs from preprocessed EEGLAB files (noise ceiling); 1,000 cluster-permutation iterations (post-stimulus, α = 0.05) for time-resolved significance.

## Limitations

- Single representative image per concept rather than multi-image averaging
- Subject-level t-tests at this concept count proved infeasible due to per-subject RDM noise (see notebook 09)
- Only two superordinate categories (animals, tools) chosen post hoc for the category-structure analysis
- RSA measures representational geometry, not mechanistic correspondence; high alignment does not imply functional equivalence (Bowers et al. 2022)

## References

Key references for the methods and dataset:

- Grootswagers, T., Zhou, I., Robinson, A. K., Hebart, M. N., & Carlson, T. A. (2022). Human EEG recordings for 1,854 concepts presented in rapid serial visual presentation streams. *Scientific Data*, 9(1), 3.
- Hebart, M. N., et al. (2019). THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images. *PLoS ONE*, 14(10), e0223792.
- Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational similarity analysis. *Frontiers in Systems Neuroscience*, 2, 4.
- Maris, E. & Oostenveld, R. (2007). Nonparametric statistical testing of EEG- and MEG-data. *Journal of Neuroscience Methods*, 164(1), 177-190.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. *ICML*.
- Kubilius, J., et al. (2019). Brain-like object recognition with high-performing shallow recurrent ANNs. *NeurIPS*.

## Author

Aadit Narayanan, Emory University. Final project for DATASCI 447.
