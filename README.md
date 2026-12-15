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

## Post-Mortem: What Separated Silver from the Top Solutions

Reviewing the top public writeups—[1st Place (0.509 Private)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/1st-place-principled-engineering-is-all-you-need), [2nd Place (0.486 Private)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model), and [6th Place (0.455 Private; 0.483 unselected)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/25-guesses-two-final-picks-6th-place)—reveals a striking pattern. We actually discovered many of the same winning ingredients independently (forward fragmentation physics, randomized SMILES training, FP32 master weights with low-precision autocast, analog-conditioned generation, embedding disagreement gating, and PMI-debiased scoring). The ~`0.10–0.12` gap between our Silver Medal (`0.383`) and the top podium (`0.486–0.509`) came down to four structural choices:

1. **Building on the public retrieval stack instead of staying fully end-to-end.**
   Nearly the entire public leaderboard (over 97% of `≥ 0.50` public teams, including public `#1`) crashed to `≤ 0.40` on the Private Leaderboard because shared public stacks leaned heavily on opaque database popularity priors, rank-1 locks, and thresholds tuned to the ~125-molecule public split. Both 2nd place (`0.569 → 0.427` with public stack vs. `0.551 → 0.486` without it) and 6th place (`0.513 → 0.359` with public stack vs. `0.467 → 0.483` without it) proved that bolting strong models onto the public stack hurt Private LB by `0.06–0.12`. 1st place sat at `#2,452` on Public LB (`0.529`) with zero public-notebook heuristics and jumped to `1st` (`0.509`, only a `-0.020` drop).
2. **Scaling *de novo* training with physics-simulated spectra.**
   While our *de novo* transformers trained on ~358k real spectra (~155k molecules), 2nd place used a fine-tuned forward simulator (GLACIER with fragment trees and realistic timsTOF acquisition plans) to synthesize **over 29 million spectra across 6 million natural-product-like molecules**—and 6th place likewise trained heavily on synthetic predicted spectra. Using our own upgraded forward physics models to generate millions of synthetic training pairs would have scaled chemical coverage by ~40×.
3. **Making *de novo* a first-class partner rather than a guarded bolt-on.**
   Because we were defending our `0.537` Public LB score, we sampled sparingly (~24 candidates per backbone), locked Rank 1 on most runs, and demanded strict multi-judge vetoes. By contrast, 1st place sampled **512 unguided SMILES per query** and blended them smoothly via a learned absence gate; 2nd place decoded **formula-first across the top 3 formulas** (160–256 samples) and scored *de novo* and database candidates inside **one unified equation** where novel structures could win Rank 1 directly; and 6th place paired an analog-conditioned writer (beam 40 across top 3 formulas) with **peak-contrastive inverse judges** (`log p(SMILES | peaks) − log p(SMILES | formula)`).
4. **Trusting noisy Public LB feedback over zero-leakage CV.**
   Several of our cleanest CV breakthroughs—including PMI-debiased inverse scoring (`log p(m|s) − log p(m)`), which both 1st and 6th place used to win Gold—dipped by `0.003–0.011` on the ~125-molecule Public LB and were reverted. The single submission where we tolerated a `-0.004` public dip to unleash *de novo* became our highest Private LB score (`0.383`).

**Takeaways for future competitions:**
- Own the full pipeline from scratch rather than anchoring to a heavily forked public baseline—especially when the public split is small or distribution-shifted.
- Invest compute early in **synthetic data generation** using strong forward/physics models before fine-tuning architectures on limited real data.
- Keep *de novo* / generative models and retrieval candidates in a **single unified scoring pool** without brittle rank-1 locks or popularity overrides.
- Trust strict zero-leakage CV when Public LB sample size makes `±0.005` swings pure noise, and always use your two final picks for genuinely distinct strategies (something we got right here, and which secured our Silver Medal).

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
