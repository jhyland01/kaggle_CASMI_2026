# CASMI 2026 — Small-Molecule Identification from Mass Spectra

Codebase and research archive for the [Enveda CASMI 2026 Kaggle Competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (**Team Molecool bois** — Johnathon Hyland & Thomas Jones).

---

## The Problem

Given tandem mass spectrometry (MS/MS) measurements of an unknown small molecule—fragments produced when a molecule is broken apart in a mass spectrometer—predict its exact 2D chemical structure as a ranked list of up to 25 candidates.

In real natural-product extracts, unknown compounds fall into three regimes of increasing difficulty:

1. **Known spectra** — Reference MS/MS spectra exist in open spectral libraries.
2. **Known structures, no spectra** — The molecule exists in chemical databases such as PubChem or COCONUT, but no reference spectrum is available.
3. **Novel structures** — The molecule is absent from public databases altogether and must be generated *de novo* directly from its fragmentation pattern.

Because you do not know ahead of time which regime a spectrum belongs to, a strong solution has to handle all three without letting one hurt the others.

---

## Our Approach

Our work evolved across two complementary tracks that ultimately merged into a single hybrid pipeline:

1. **Pure *de novo* elucidation** — Training end-to-end spectrum-to-SMILES neural generators from scratch (with zero database lookup), exploring multiple molecular rootings, graph fragmentation physics, and latent-space reasoning trained with commitment tuning.
2. **Physics-grounded retrieval + gated *de novo*** — Combining open spectral libraries, large-scale structure retrieval, and an ensemble of independent **forward physics predictors** (models that predict a mass spectrum *from* a candidate molecule), paired with a learned difficulty gate that brings in outsider rescue and *de novo* generation only where database models show real disagreement.

### End-to-End Pipeline

```mermaid
flowchart LR
    S["MS/MS Spectra"] --> LIB["Spectral Libraries"]
    S --> DB["Structure Databases"]
    LIB --> POOL["Candidate Pool"]
    DB --> POOL
    POOL --> PHYS["Forward Physics"]
    S --> PHYS
    PHYS --> GATE{"Embedding Disagreement"}
    GATE -- "Low" --> OUT["Top-25 Predictions"]
    GATE -- "Medium" --> RES["Outsider Rescue"]
    GATE -- "High" --> DN["De Novo Engine"]
    RES --> COURT["Verification Court"]
    DN --> COURT
    COURT --> OUT

    classDef io fill:#e8f1fb,stroke:#2563eb,color:#0f172a
    classDef phys fill:#dcfce7,stroke:#16a34a,color:#0f172a
    classDef gate fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef dn fill:#ede9fe,stroke:#7c3aed,color:#0f172a

    class S,OUT io
    class PHYS,COURT phys
    class GATE gate
    class DN,RES dn
```

**How the stages work together:**

- **Candidate Retrieval & Spectral Matching** gathers plausible structures matching the measured precursor mass from open spectral libraries and structure databases.
- **Forward Physics Reranking** evaluates candidates by predicting what their MS/MS spectra *should* look like under positive mode, negative mode, and multiple adduct/collision-energy conditions. Predicting spectra from molecules avoids database popularity bias and generalizes to unseen natural products.
- **Cross-Formula Correction & Outsider Rescue** catches cases where the initial top-ranked structure has the wrong molecular formula, and searches overflow/analog candidate pools when the main shortlist collapses.
- **Embedding-Space Disagreement Gate** embeds each model's top candidates into a shared chemical fingerprint space and measures how far apart their geometric medians lie. When independent models agree tightly, database rankings stay protected; as disagreement rises, the system smoothly opens slots for rescued and *de novo* structures.

---

## Inside the *De Novo* Engine

For molecules absent from PubChem and COCONUT, retrieval alone scores zero. Our *de novo* engine combines diverse generative architectures with chemical refinement and strict multi-model verification so novel guesses only enter the final ranking when supported by independent physical evidence.

```mermaid
flowchart TD
    IN["Hard MS/MS Spectra"] --> ENC["Spectral Encoder"]

    subgraph GEN["Diverse Generative Backbones"]
        direction LR
        M1["Canonical SMILES"]
        M2["Latent Reasoning"]
        M3["Discrete Thoughts"]
        M4["Randomized SMILES"]
    end

    ENC --> GEN
    GEN --> REF["Mass Repair & Edits"]
    REF --> BIO["Biotransformations"]
    BIO --> CONS["Embedding Consensus"]

    subgraph VER["Multi-Judge Verification"]
        direction LR
        J1["Fragmentation Physics"]
        J2["Adduct & Kinetics"]
        J3["Spectral Similarity"]
    end

    CONS --> VER
    VER --> RANK["Confidence-Gated Insertion"]
    RANK --> OUT["Final Top-25 List"]

    classDef io fill:#e8f1fb,stroke:#2563eb,color:#0f172a
    classDef gen fill:#ede9fe,stroke:#7c3aed,color:#0f172a
    classDef chem fill:#fef3c7,stroke:#d97706,color:#0f172a
    classDef ver fill:#dcfce7,stroke:#16a34a,color:#0f172a

    class IN,OUT io
    class ENC,M1,M2,M3,M4 gen
    class REF,BIO,CONS,RANK chem
    class J1,J2,J3 ver
```

**Core ideas behind the *de novo* track:**

- **Multi-paradigm generation** — Combining standard canonical SMILES decoders, randomized SMILES augmentation, and **latent-reasoning decoders** (both continuous recurrent thinking steps and discrete unannotated latent tokens trained with commitment-tuned reinforcement learning) substantially widens structural coverage over any single model.
- **Exact-mass repair & biotransformations** — Raw neural outputs frequently land close to the true scaffold while missing the exact precursor mass by a small functional group. Lightweight deterministic edits, regioisomer shifts, and single-step metabolic transformations convert near-misses into exact-mass candidates.
- **Two-sided chemical consensus** — Just as disagreement across database models signals retrieval failure, tight convergence across independent *de novo* backbones in chemical embedding space signals a trustworthy structural hypothesis.
- **Independent verification court** — Generated candidates are scored head-to-head against the database shortlist by independent forward fragmentation, adduct/kinetics, and spectral similarity models. The required winning margin and allowable rank slot scale smoothly with predicted database failure.

---

## Key Takeaways from the Journey

- **Forward physics is the cleanest generalization signal.** Models that simulate fragmentation from a candidate's molecular graph do not inherit database citation bias, making them far more reliable on unseen natural products and minor adducts than purely discriminative rerankers.
- **Latent reasoning transfers cleanly beyond text.** Giving a spectrum-to-SMILES transformer room to refine an internal representation—either through continuous residual loops or discrete commitment-tuned latent tokens—measurably improves discovery on difficult, out-of-distribution molecules without requiring hand-labeled reasoning traces.
- **Knowing *when* to switch matters as much as the generator itself.** Aggressively inserting *de novo* candidates everywhere displaces valid database hits; gating insertion on chemical-embedding disagreement and requiring multi-judge physics consensus protects easy molecules while unlocking novel predictions where databases fail.

---

## Repository Structure

This repository contains **source code only**—no competition datasets, external spectral libraries, trained checkpoints, or credentials are stored here.

| Path | Description |
| :--- | :--- |
| `lm/` | Pure *de novo* spectrum-to-SMILES architectures, residual encoders, latent reasoning & commitment-tuning modules, multi-root decoders, graph fragmentation scorers, and training launch scripts |
| `training/` | End-to-end training scripts for forward physics models, adduct/collision-energy fine-tuning, continuum disagreement gates, open-data builders, and *de novo* model selection |
| `route2/` | Hybrid retrieval fusion, cross-formula rescue, outsider rescue, *de novo* verification courts, and reproducible Kaggle notebook builders across our full iteration history |
| `tests/` | Edge-case unit tests, concurrent multi-GPU stress tests, and submission integrity/compliance verifiers |
| `casmi-2026-*.ipynb` | Exploratory analysis, preprocessing, Bayesian collision-energy modeling, SMILES language model, and standalone pure *de novo* notebooks |
| `metric.py` | Local implementation of the competition MRR@25 evaluation metric |

---

## Reproducing the Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Training and notebook-builder scripts read paths from environment variables when needed (defaulting to the repository root):

```bash
export CASMI_ROOT="$(pwd)"
export CASMI_SCRATCH="$(pwd)/scratch"
export KAGGLE_API_TOKEN="<your-kaggle-token>"   # only needed for Kaggle upload/download scripts
```

See [training/README.md](training/README.md) for detailed dataset-building and model-training commands.

---

## Data Compliance & License

- **Code license:** MIT (see [LICENSE](LICENSE)).
- **Open data only:** All training and inference pipelines strictly exclude proprietary or restricted spectral libraries (such as NIST, METLIN, Wiley, mzCloud, HMDB, and CASMI test subsets) and rely exclusively on the official competition dataset plus openly licensed public resources (e.g., MassBank, GNPS, MSnLib, PubChem, COCONUT, and LOTUS), retaining upstream licenses and attributions.
