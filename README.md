![My Photo](PathSyn_Workflow.png)
# PerturbSyn: A Dual-Path Deep Learning Framework for Drug Synergy Prediction

PerturbSyn is a deep learning framework for **binary drug synergy prediction** from drug-pair and cell-line inputs. It combines molecular graph and ECFP representations with cell-line gene expression, pathway-level drug perturbation, and protein–protein interaction (PPI) graph attention.

> **Status:** This README describes the uploaded training code. The separate preprocessing, evaluation, and inference scripts were not provided for review; their exact commands and input formats should be documented before a public release. No benchmark performance or published citation is claimed here.

## Overview

Given a triplet **(drug A, drug B, cell line)**, PerturbSyn predicts the probability of the positive (`1`) class.

- **Pathway-aware branch:** each drug's ECFP fingerprint is encoded and combined with cell-line gene expression to estimate pathway-specific perturbations. A graph attention network processes the resulting unified PPI graph, and attention pooling produces a cell-context representation.
- **Molecular graph branch:** shared graph transformer layers encode the molecular graphs of the two drugs, followed by global max pooling.
- **Classifier:** the two drug graph representations and pathway/PPI-derived context are concatenated and passed to a neural classifier. The output includes class logits and the positive-class probability (`prob`).

The pathway graph implementation supports pathway coverage ratios from optional canonical pathway definitions. The uploaded code describes 54 pathways, although the actual subset is determined by the supplied pathway data and optional `--pathway_subset` argument.

## Repository layout

```text
PathSyn/
├── src/                    # Model, data loaders, metrics, training code
│   ├── train.py
│   ├── config.py
│   ├── model.py
│   ├── drug_synergy_classifier.py
│   ├── drug_synergy_dataset.py
│   ├── pathway_graph.py
│   ├── pathway_perturbation_dual_context.py
│   ├── ppi_graph_encoder.py
│   ├── classification_metrics.py
│   └── utils.py
├── preprocessing/          # Data preparation scripts
├── evaluation/             # evaluate.py (standalone evaluation)
├── inference/              # predict_unlabeled_triplets.py
├── data/                   # Dataset splits and preprocessed features
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Requirements include Python, PyTorch, PyTorch Geometric, NumPy, pandas, scikit-learn, and tqdm. A CUDA-capable GPU is recommended for training; follow the installation instructions for PyTorch and PyTorch Geometric matching your CUDA/PyTorch versions.

```bash
git clone https://github.com/YOUR_USERNAME/PerturbSyn_.git
cd PerturbSyn_
unzip data.zip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Replace `YOUR_USERNAME` with the repository owner. The dependencies and supported versions in `requirements.txt` should be verified in the environment used to train PerturbSyn.

## Required training inputs

The training script expects these paths, relative to the **repository root** by default:

| File | Purpose |
| --- | --- |
| `data/train.csv` | Labeled training triplets |
| `data/val.csv` | Labeled validation triplets |
| `data/test.csv` | Labeled test triplets |
| `data/cell_features.pt` | Mapping of cell-line identifiers to expression feature vectors |
| `data/drug_features.pt` | Mapping of drug identifiers to `graph` (PyG `Data`) and `ecfp` (tensor) features |
| `data/pathway_subgraphs.pt` | Pathway-specific PPI subgraphs |
| `data/pathway_masks.pt` | Contains `pathway_names` used by the graph builder |
| `data/manifest.json` | Optional feature metadata, including `n_genes` and `ecfp_nbits` |
| `data/pathways_filtered.pkl` | Optional canonical pathway gene sets for coverage calculation |

`config.py` also defines `--ppi_topology` (default `data/ppi_topology.pt`), but the uploaded `train.py` does not directly load this argument.

The triplet tables must contain `drug_a`, `drug_b`, and `cell_line`. For the training command below they must also contain `label`, encoded as **0 or 1**. Each referenced drug and cell line must have matching entries in the corresponding feature dictionaries.

**Data availability:** State here which files are included in the repository, which are downloaded separately, their provenance and redistribution terms, and any commands needed to generate them. Avoid distributing restricted datasets or private data.

## Training

Run commands from the **PathSyn root directory** (`cd PathSyn`), not from inside `src/`, because data paths are relative to the current working directory.

The reported training configuration is:

```bash
PYTHONPATH=src python src/train.py \
  --device cuda \
  --target_column label \
  --use_raw_label \
  --epochs 100 \
  --lr 0.0005 \
  --patience 30
```

`--target_column label --use_raw_label` uses the existing binary labels rather than deriving labels from a numerical synergy score. `--epochs` gives the maximum number of epochs, while `--patience` controls early stopping based on the validation selection metric (AUPRC by default).

The uploaded training code uses **CrossEntropyLoss**, **AdamW**, and a **OneCycleLR** learning-rate schedule (10% warmup followed by cosine annealing). It selects and saves the best model according to the validation metric, then loads that checkpoint to evaluate the validation and test sets.

Default settings include batch size 32, seed 42, and a decision threshold of 0.5. Other options are defined in `src/config.py`; for example:

```bash
PYTHONPATH=src python src/train.py --device cpu --target_column label --use_raw_label --epochs 100 --lr 0.0005 --patience 30
```

This CPU example may be significantly slower. `--device cuda` falls back to CPU if CUDA is unavailable in the uploaded training script.

### Outputs

The best validation checkpoint is written by default to:

```text
checkpoints/best_model.pth
```

It includes model and optimizer states, epoch, validation score, metric name, and training arguments. Keep large checkpoints outside normal Git history unless deliberately distributed through Git LFS or an external model host.

## Evaluation

The shared `src/classification_metrics.py` computes ROC-AUC, AUPRC, accuracy, precision, recall, specificity, balanced accuracy, F1, and Matthews correlation coefficient (MCC). The training script evaluates the best checkpoint on both the validation and test sets.

A separate `evaluation/evaluate.py` is organized for standalone evaluation. **Add its actual command-line usage here after verifying the script**, including how to select a checkpoint and test dataset.

## Inference on unlabeled triplets

The `inference/predict_unlabeled_triplets.py` script is intended for prediction on new drug–drug–cell-line triplets without ground-truth labels. **Document its exact command, required input columns, feature files, checkpoint path, and output format after verifying that script.**

## Preprocessing

Scripts in `preprocessing/` prepare the dataset and cached features used by the model. To make the project reproducible, document the order in which these scripts are run, their external input sources, and the generated files under `data/`.

## Reproducibility notes

- Preserve the exact split definitions used for reported experiments.
- Record the Python/PyTorch/PyTorch Geometric versions, GPU details, and random seed.
- Keep a record of dataset provenance, preprocessing parameters, and the saved checkpoint.
- Report dataset sizes, class balance, and independently measured evaluation results; do not infer performance from the architecture alone.
- Load `.pt` and `.pth` files only from trusted sources, because the code uses `torch.load(..., weights_only=False)`.

## Citation and license

If you use PerturbSyn in your work, please cite the associated publication when one is available. Add the actual paper details and an appropriate `LICENSE` file before publishing, after confirming you have rights to distribute the software and data.
