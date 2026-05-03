# CNN–EEG Representational Alignment

**Which convolutional and transformer vision models best match the brain's visual response dynamics?**

This project compares representations from ResNet50 (supervised CNN) and CLIP ViT-B/32 (contrastively trained vision transformer) to human EEG responses recorded during rapid object viewing, using the [THINGS-EEG1](https://openneuro.org/datasets/ds003825) dataset. The core method is time-resolved Representational Similarity Analysis (RSA).

## Headline result

![Time-resolved RSA](results/rsa_timecourse.png)

Each trace shows the Spearman correlation between a model's representational dissimilarity matrix (RDM) and the EEG RDM at each millisecond post-stimulus. Peaks indicate when brain representations most resemble each model.

## Pipeline

```
data/things-eeg1-raw/  ──► 01_preprocess_eeg.ipynb       ──► eeg_rdm_input.npy
data/things-images/    ──► 02_extract_cnn_features.ipynb ──► cnn_rdms.npz
                                          │
                                          └─► 03_rsa.ipynb ──► results/rsa_timecourse.png
```

| Stage | Language | Why |
|---|---|---|
| EEG preprocessing | Python (MNE) | MNE-Python is the field standard for BIDS EEG |
| CNN feature extraction | Python (torch, CLIP) | Deep learning ecosystem lives in Python |
| RSA + visualization | Python (scipy, seaborn) | Keeps MVP in a single environment; R port planned |

## Quickstart

```bash
# 1. Set up Python env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git

# 2. Download data (see data/README.md)

# 3. Launch notebooks and run in order
jupyter lab  # or open notebooks/*.ipynb in VS Code
# Run: 01_preprocess_eeg.ipynb -> 02_extract_cnn_features.ipynb -> 03_rsa.ipynb
```

## Methods (MVP)

**EEG preprocessing.** Raw BrainVision recordings are bandpass filtered (0.1–100 Hz), notch filtered (50 Hz), downsampled to 250 Hz, and epoched from −100 to 600 ms with baseline correction. Trials are averaged within each concept to produce one ERP per channel per concept.

**Model features.** For each of N concepts, one representative image is passed through ResNet50 (layers 1–4 plus avgpool) and CLIP ViT-B/32 (final image embedding). Each layer produces an N × N RDM using 1 − Pearson correlation across concept activation vectors.

**RSA.** At each EEG timepoint, an N × N EEG RDM is built from the channel pattern across concepts. Lower-triangle entries of EEG and model RDMs are compared with Spearman rank correlation, yielding a time course of alignment per model layer.

## Roadmap (robustness phase)

The MVP prioritizes end-to-end correctness. The following extensions are planned over the next two weeks:

- Average CNN features across multiple exemplars per concept (not just one image)
- Add noise ceiling via split-half reliability of EEG RDMs
- Permutation tests with cluster-based correction for temporal inference
- Extend to all THINGS-EEG1 subjects; mixed-effects modeling across subjects
- Add more architectures (AlexNet, VGG16, CORnet-S, DINOv2) for a broader comparison
- Linear encoding analysis as a complementary method to RSA
- Searchlight RSA across electrode neighborhoods for spatial resolution
- Port analysis + plots to R/tidyverse as a parallel implementation

## Repository structure

```
cnn-eeg-rsa/
├── notebooks/
│   ├── 01_preprocess_eeg.ipynb
│   ├── 02_extract_cnn_features.ipynb
│   └── 03_rsa.ipynb
├── data/            # gitignored; see data/README.md for download steps
├── results/         # CSVs and PNGs
├── requirements.txt
└── README.md
```

## References

- Hebart et al. (2023). *THINGS-data: A multimodal collection of large-scale datasets for investigating object representations.* eLife.
- Gifford et al. (2022). *A large and rich EEG dataset for modeling human visual object recognition.* NeuroImage.
- Cichy, Khosla, Pantazis, Torralba, Oliva (2016). *Comparison of deep neural networks to spatio-temporal cortical dynamics of human visual object recognition reveals hierarchical correspondence.* Scientific Reports.
- Kriegeskorte, Mur, Bandettini (2008). *Representational similarity analysis.* Frontiers in Systems Neuroscience.
