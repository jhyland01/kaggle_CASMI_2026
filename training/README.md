# CASMI 2026 — Team Molecool bois MIT Training & Reproduction Suite

**Team:** Johnathon Hyland & Thomas Jones (*Molecool bois*)  
**Competition:** [Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)  
**Code License:** MIT (see [LICENSE](LICENSE)). All upstream third-party datasets and published pretrained models retain their original licenses and attribution notices.

## Compliance & Reproducibility (Host Rules 745072, 745841, 750330)

1. **Zero Proprietary/Restricted Spectral Libraries (Host Rule 750330):** Strictly zero NIST, CASMI, METLIN, Wiley, mzCloud, HMDB, Metabolon, SCIEX, or propagated/DEREPLICATOR spectra appear in either training or inference.
2. **100% Open-Source MIT Training Scripts (Host Rule 745841):** Every custom model weight and learned prior table produced by our team is trained deterministically by the MIT scripts below (plus our Route-1 *de novo* scripts in `../lm/`). Zero undocumented third-party wrappers (`nakhun/casmi26-extlib2` and `ishankarnick/casmi26-vtlp` are completely removed in Option A / `v90+`).
3. **Permitted Training Data (Host Rule 745072):**
   - Competition `train.parquet` (cleared as open-source for competition training per Discussion 745072)
   - Primary open-access MS/MS libraries built by `build_open_ms2_clean.py`: **MSnLib** (Zenodo `21105617`, CC BY 4.0, pseudo-MS2 excluded per record) + whitelisted **GNPS2** experimental libraries (CC0 1.0)
   - Per-record-attributed public Kaggle libraries: `samartalwar/casmi-2026-spectral-library-massbankharmonized` (MS2 only, `~is_casmi_subset`, excluding `CASMI2013` authors/copyright) and `taeyangg4/casmi26-extlib-gnps-full` (strictly excluding `NIST|CASMI|METLIN|WILEY|MZCLOUD|HMDB|METABOLON|SCIEX|DEREPLICATOR`)
   - Open public structure repositories: COCONUT (CC0), LOTUS (CC BY 4.0), PubChem / PubChemLite (NLM Public Domain / CC BY 4.0), ChEBI & LIPID MAPS LMSD (CC BY 4.0), NPAtlas (CC BY-NC 4.0, non-commercial with attribution).

## Reproduction Commands

### 1. Primary Open-Access External MS/MS Library (`open_ms2_clean/`)
```bash
python3 training/build_open_ms2_clean.py \
  --work_dir /content/open_ms2_dl \
  --out_dir /content/out/open_ms2_clean
```
Outputs `open_ms2_meta.parquet`, `open_ms2_offsets.npy`, `open_ms2_mz_flat.npy`, `open_ms2_in_flat.npy`, `MANIFEST.json` (primary URLs + SHA256s), and `LICENSE_NOTICES.md`.

### 2. MIT Virtual Natural-Product Learned Prior (`vt_lp_mit.npy`)
```bash
python3 training/train_vt_lp_mit.py \
  --data_dir /content/data \
  --out_dir /content/out \
  --pool_sample 32000 \
  --vt_sample 1600000
```
Trains 5-fold parent-grouped (`GroupKFold` by `pid`) LightGBM + 3-seed PyTorch MLP ensembles over both `Pool-LOO` 1-step `derive.py` real-NP survival and `PubChem`-reported virtual-derivative likelihood (`vt_pc`, non-leaky features only), scoring all 47,702,520 rows of `casmi26-vt0` into `vt_lp_mit.npy` (`float16`).

### 3. Option-A Spotless NP-Ext Models (All 5 Orthogonal Checkpoints)
```bash
python3 training/train_optionA_np_ext_all.py
```
Produces:
- `fpnet_full1_optA_wise85_fp16.pt` (from `ahmedberatozer/casmi26-fpnet-full1`, `WiSE-0.85`, seed 77)
- `fpnet_0_optA_wise85_fp16.pt` (from `ahmedberatozer/casmi26-v3-models/fpnet_0.pt`, `WiSE-0.85`, seed 101)
- `fpnet_1_optA_wise85_fp16.pt` (from `ahmedberatozer/casmi26-v3-models/fpnet_1.pt`, `WiSE-0.85`, seed 202)
- `dreamsfp_d2_optA_wise80_delta.pt` (from `ahmedberatozer/casmi26-dreamsfp-d2`, `freeze_k=3`, `WiSE-0.80`, seed 2029)
- `fr_model_optA_wise.pt` (from `taeyangg4/casmi26-fr3to25-clean`, 5L GINE, 8 epochs, `alpha=1.0`, seed 42)

### 4. Polarity-Aware Adduct Ionization (`APRIOR`) + `NPX` + `E180X`
```bash
python3 training/train_aprior_npx_e180x.py
```
Produces `v88_npx_aprior_full.pkl.gz` strictly from `train.parquet` + `natural_products.parquet` + `pool_meta.parquet`.

### 5. Route-1 Pure *De Novo* Backbones (`v81`, `0.240` Pure *De Novo* LB) & `C2MS-v3` Forward Physics
See `../lm/`:
- `lm/c2ms_v3_physics.py` (`c2ms_v3_swa_fp16.pt`, 2-channel 2D-Graphormer forward MS/MS simulator)
- `lm/backbone4_core_rooted.py`, `lm/backbone5_anchor_rooted.py`, `lm/backbone8_dca_train.py`, `lm/backbone8_isodpo_train.py`, `lm/backbone9_multiroot_train.py`, `lm/backbone10_multispec_train.py` (5-Rep 12L DCA pure *de novo* SMILES generators).
