# CASMI 2026 — Small-Molecule Identification from Mass Spectra

**Silver Medal** out of **7,425 teams** in the [Enveda CASMI 2026 Kaggle Competition](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (**Team Molecool bois** — Johnathon Hyland & Thomas Jones).

---

## Result & Highlight

The competition evaluated predictions on a **31% Public / 69% Private** leaderboard split using **MRR@25** (exact 2D structure match across up to 25 ranked candidates per molecule).

When the hidden Private Leaderboard unlocked, scores dropped sharply across the field as novel, non-database structures carried far greater weight. In a clean head-to-head comparison on our identical database engine, adding our **gated *de novo* latent-reasoning ensemble** lifted our Private Leaderboard score from **`0.381` (database-only)** to **`0.383` (hybrid database + *de novo*)**, securing a **Silver Medal**.

---

## The Problem

Given tandem mass spectrometry (MS/MS) measurements of an unknown small molecule—fragments produced when a molecule breaks apart inside a mass spectrometer—predict its exact 2D chemical structure.

In real natural-product extracts, unknown compounds fall into three regimes of increasing difficulty:

1. **Known spectra** — Reference MS/MS spectra exist in open spectral libraries.
2. **Known structures, no spectra** — The molecule exists in chemical databases such as PubChem or COCONUT, but no reference spectrum is available.
3. **Novel structures** — The molecule is absent from public databases altogether and must be generated *de novo* directly from its fragmentation pattern.

Because you do not know ahead of time which regime a spectrum belongs to, a strong system has to excel on known compounds without suppressing *de novo* discovery when databases fail.

---

## Our Approach

Our work developed along two complementary tracks that ultimately merged into one hybrid system:

1. **Pure *de novo* elucidation** — Training end-to-end spectrum-to-SMILES neural transformers from scratch (zero database lookup), combining deep cross-layer residual encoders, multiple molecular representations, forward fragmentation physics, and **latent-space reasoning trained with commitment tuning**.
2. **Physics-grounded retrieval + confidence-gated *de novo*** — Combining open spectral libraries, large-scale structure retrieval, and independent **forward physics predictors** (models that simulate a spectrum *from* a candidate molecular graph), paired with a learned **embedding-disagreement gate** that shifts weight toward outsider rescue and *de novo* generation when database models disagree.

### End-to-End Pipeline

![End-to-End Identification Pipeline](docs/diagrams/pipeline_overview.svg)

**How the stages work together:**

- **Candidate Retrieval & Spectral Matching** collects plausible structures matching the measured precursor mass from open spectral libraries and chemical databases.
- **Forward Physics Reranking** scores candidates by predicting what their MS/MS spectra *should* look like across positive mode, negative mode, multiple adducts, and stepped collision energies—avoiding database popularity bias.
- **Cross-Formula Fix & Outsider Rescue** corrects wrong molecular-formula top picks and recovers candidates from overflow and analog pools when the primary shortlist collapses.
- **Embedding-Space Disagreement Gate** embeds each model's top picks into a shared chemical fingerprint space and measures the distance between their geometric medians. Tight agreement protects database rankings; high disagreement smoothly opens slots for verified rescues and *de novo* structures.

### Confidence Transfer via Embedding-Space Spread

Rather than relying on raw scalar confidence scores, the continuum disagreement gate projects each retrieval and forward-physics model's top candidates into a shared L2-normalised chemical fingerprint space (**1024-bit Morgan radius-2 + 167-bit MACCS keys**) and measures their spread around geometric medians. Tight scaffold agreement keeps database rankings intact, whereas wide scatter flags likely missing or novel compounds and hands control to the 5-backbone purely generative engine and multi-judge verification court:

![Confidence Transfer via Embedding-Space Spread](docs/diagrams/embedding_confidence_gate.svg)

---

## Inside the *De Novo* Architecture

For novel molecules absent from PubChem and COCONUT, retrieval alone scores zero. Our *de novo* engine pairs a **DeepCrossAttention spectral encoder** with a **latent-reasoning SMILES decoder**—giving the model internal thinking steps before emitting atoms—followed by chemical mass repair, backbone consensus, and multi-judge verification.

![De Novo Latent-Reasoning Architecture](docs/diagrams/denovo_architecture.svg)

**Core ideas behind the *de novo* track:**

- **DeepCrossAttention spectral encoding** — Exact-mass Fourier embeddings feed a 12-layer encoder with learned cross-layer residual mixing so raw fragment mass information stays directly accessible to the decoder.
- **Latent reasoning without annotated rationales** — We combined continuous recurrent thinking loops (attention-weighted residual updates) and discrete unannotated latent thought tokens trained via commitment-tuned reinforcement learning, alongside canonical and randomized SMILES decoders.
- **Mass repair & biotransformations** — Raw neural samples often recover the core scaffold while missing the exact precursor mass by a small group. Lightweight 1-step edits, regioisomer shifts, and metabolic SMARTS transformations turn near-misses into exact-mass candidates.
- **Two-sided consensus & multi-judge court** — Candidates generated across five diverse backbones are prioritized by chemical-embedding consensus (geometric median) and must beat the database shortlist across independent forward fragmentation, adduct/kinetics, and spectral similarity models before entering the final Top-25.

---

## Key Takeaways

- **Forward physics generalizes best.** Predicting a spectrum directly from a candidate's molecular graph avoids training-set citation shortcuts and holds up across unseen natural products and minor adducts.
- **Latent reasoning works beyond text.** Letting a spectrum-to-SMILES transformer refine an internal latent state before decoding improves exact-structure discovery on hard, out-of-distribution molecules without needing human-written rationales.
- **Confidence-gated *de novo* delivers real Private-LB lift.** Even when a more active *de novo* gate looks slightly noisier on a small, easier public split, it pays off directly on a harder private split rich in novel structures.

---

## Repository Structure

This repository contains **source code and vector diagrams only**—no competition datasets, external libraries, model weights, or credentials are stored here.

| Path | Description |
| :--- | :--- |
| `lm/` | Pure *de novo* spectrum-to-SMILES architectures, DeepCrossAttention encoders, latent reasoning & commitment-tuning modules, multi-root decoders, graph fragmentation scorers, and training launch scripts |
| `training/` | End-to-end training scripts for forward physics models, adduct/collision-energy fine-tuning, continuum disagreement gates, open-data builders, and *de novo* model selection |
| `route2/` | Hybrid retrieval fusion, cross-formula rescue, outsider rescue, *de novo* verification courts, and reproducible Kaggle notebook builders across our full iteration history |
| `tests/` | Edge-case unit tests, concurrent multi-GPU stress tests, and submission integrity/compliance verifiers |
| `docs/` | Pure-Python SVG generator (`generate_diagrams.py`) and vector architecture diagrams (`diagrams/*.svg`) |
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

To regenerate or customize the SVG diagrams:

```bash
python3 docs/generate_diagrams.py
```

See [training/README.md](training/README.md) for detailed dataset-building and model-training commands.

---

## Data Compliance & License

- **Code license:** MIT (see [LICENSE](LICENSE)).
- **Open data only:** All training and inference pipelines strictly exclude proprietary or restricted spectral libraries (such as NIST, METLIN, Wiley, mzCloud, HMDB, and CASMI test subsets) and rely exclusively on the official competition dataset plus openly licensed public resources (e.g., MassBank, GNPS, MSnLib, PubChem, COCONUT, and LOTUS), retaining upstream licenses and attributions.
