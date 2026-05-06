# TamGen Full Reproduction

A simplified full-pipeline reproduction of **TamGen: drug design with target-aware molecule generation through a chemical language model**.

This project implements a compact, runnable reproduction of the main TamGen workflow, including chemical language model pretraining, pocket-ligand fine-tuning, target-aware molecule design, seed-conditioned refinement, and SMILES validity filtering.

> This repository is not an official implementation of TamGen.  
> It is an independent educational/research reproduction based on the paper's main methodology.

---

## Overview

TamGen is a target-aware molecule generation method designed for structure-based drug discovery. The original paper proposes a pipeline based on:

- a GPT-like chemical language model for SMILES generation
- a protein pocket encoder for target-aware generation
- a VAE-style contextual encoder for seed-conditioned molecule refinement
- a Design-Refine workflow for generating and improving candidate molecules

This repository reproduces the core idea in a simplified but runnable form. The goal is not to fully match the original paper's large-scale results, but to build a clear and executable version that helps understand the method and its engineering workflow.

---

## Project Structure

```text
.
├── docs/
│   └── project notes and explanation documents
├── examples/
│   └── tiny example datasets and pocket input files
├── runs/
│   └── training outputs and generated checkpoints
├── tamgen_full/
│   ├── data/
│   │   └── dataset and preprocessing utilities
│   ├── models/
│   │   └── model components including protein encoder, contextual encoder, and decoder
│   ├── scripts/
│   │   └── runnable scripts for pretraining, fine-tuning, design, and refine generation
│   ├── utils/
│   │   └── common utilities for training, saving, and filtering
│   ├── chemistry.py
│   ├── config.py
│   └── vocab.py
└── requirements.txt
Main Features
1. Chemical Language Model Pretraining

The project includes a simplified pretraining stage for an autoregressive SMILES decoder.

The original TamGen paper pretrains the compound decoder on a large PubChem SMILES corpus. In this reproduction, a smaller example dataset is used to make the workflow runnable on a local machine.

2. Pocket-Ligand Fine-Tuning

The fine-tuning stage trains the model on pocket-ligand style examples. The model learns to condition molecule generation on protein pocket information.

3. Target-Aware Design Generation

The generate_design.py script performs de novo molecule generation from pocket information.

This corresponds to the Design stage in the TamGen workflow, where the model generates molecules based on a target protein pocket.

4. Seed-Conditioned Refine Generation

The generate_refine.py script supports molecule refinement using both pocket information and a seed molecule.

This corresponds to the Refine stage in the original Design-Refine pipeline.

5. SMILES Validity Filtering

Generated molecules are filtered using basic SMILES validity checks.

The filtering step records:

raw generated count
valid SMILES count
unique SMILES count
valid ratio
unique ratio
invalid samples and reasons

This makes the output easier to analyze and prevents invalid generations such as <unk> tokens from being treated as valid molecules.

Installation

Create and activate a conda environment:

conda create -n tamgen-full python=3.10 -y
conda activate tamgen-full

Install dependencies:

pip install -r requirements.txt

If RDKit installation fails through pip, install it with conda:

conda install -c conda-forge rdkit -y
Quick Start
1. Pretrain the SMILES Decoder
python -m tamgen_full.scripts.pretrain_pubchem \
  --train-txt examples/pubchem_tiny_train.txt \
  --val-txt examples/pubchem_tiny_val.txt \
  --output-dir runs/pretrain_tiny \
  --epochs 3 \
  --batch-size 16 \
  --max-len 96

Expected output:

runs/pretrain_tiny/best_decoder.pt
2. Fine-Tune on Pocket-Ligand Pairs
python -m tamgen_full.scripts.finetune_pairs \
  --train-json examples/pairs_tiny_train.jsonl \
  --val-json examples/pairs_tiny_val.jsonl \
  --pretrained runs/pretrain_tiny/best_decoder.pt \
  --output-dir runs/finetune_tiny \
  --epochs 5 \
  --batch-size 8

Expected output:

runs/finetune_tiny/best_model.pt
3. Design Molecule Generation
python -m tamgen_full.scripts.generate_design \
  --checkpoint runs/finetune_tiny/best_model.pt \
  --pocket-json examples/clpp_like_pocket.json \
  --num-samples 32

This generates molecules using only pocket information.

Example output format:

{
  "mode": "design",
  "raw_count": 32,
  "valid_count": 10,
  "unique_count": 8,
  "valid_ratio": 0.3125,
  "unique_ratio": 0.25,
  "smiles": [
    "example_smiles_1",
    "example_smiles_2"
  ],
  "invalid_samples": []
}
4. Refine Molecule Generation
python -m tamgen_full.scripts.generate_refine \
  --checkpoint runs/finetune_tiny/best_model.pt \
  --pocket-json examples/clpp_like_pocket.json \
  --seed-smiles "Oc1ccccc1" \
  --num-samples 32

This generates molecules conditioned on both the target pocket and a seed molecule.

Method Alignment with the TamGen Paper

This reproduction follows the main methodological structure of TamGen:

Paper Component	This Repository
GPT-like chemical language model	Autoregressive SMILES decoder
Protein pocket encoder	Pocket encoder using amino acid and coordinate features
Distance-aware attention	Simplified distance-aware attention module
VAE-style contextual encoder	Contextual encoder for seed-conditioned generation
Design stage	generate_design.py
Refine stage	generate_refine.py
Duplicate / invalid molecule filtering	SMILES cleaning and validity statistics
Differences from the Original Paper

This project is a simplified reproduction, so the results are not expected to match the original paper.

Major differences include:

Dataset scale

The original paper pretrains the compound decoder on 10 million PubChem SMILES and fine-tunes on large-scale pocket-ligand datasets.
This repository uses tiny example datasets for local reproducibility.

Training scale

The original model is trained with much larger compute resources and longer training schedules.
This reproduction is designed to run on a personal computer.

Model scale

The original TamGen model uses a larger GPT-like decoder and full-scale training settings.
This reproduction uses a smaller architecture for easier execution and debugging.

Evaluation pipeline

The original paper includes docking, Ligandformer screening, commercial library search, synthesis, and biological assays.
This repository focuses on the model generation pipeline and basic SMILES filtering.

Result quality

Because this reproduction uses small datasets and short training, generated molecules may have limited diversity and lower validity compared with the original paper.

Current Reproduction Status

The current version supports:

 SMILES decoder pretraining
 pocket-ligand fine-tuning
 target-aware design generation
 seed-conditioned refine generation
 checkpoint saving and loading
 SMILES validity filtering
 basic generation statistics

The current version does not yet include:

 full PubChem-scale pretraining
 full CrossDocked2020-scale fine-tuning
 complete docking evaluation
 Ligandformer screening
 commercial library analog search
 biological assay validation
Example Use Case

This repository can be used to understand how a target-aware molecular generation pipeline works at a code level.

It is suitable for:

learning the TamGen paper methodology
studying molecule generation with SMILES language models
understanding pocket-conditioned generation
experimenting with design and refine generation modes
building a small reproducible research project for educational purposes
Notes

The generated molecules in this repository should not be interpreted as real drug candidates.

This project is intended for research learning and reproduction practice only. Any real drug discovery application would require rigorous downstream evaluation, including docking, ADMET prediction, synthesis feasibility analysis, and biological validation.

Citation

If you use this repository as a learning or reproduction reference, please cite the original TamGen paper:

TamGen: drug design with target-aware molecule generation through a chemical language model.
Nature Communications, 2024.
