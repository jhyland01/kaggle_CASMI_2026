"""Modular Route-2 Hybrid Retrieval + De Novo Stack for CASMI 2026 (built on locked v81 0.240 LB base).

Modules:
  - v82_extlib.py      : Constituent #1 — 4-source NIST/CASMI-clean precursor-masked spectral entropy library (T+A+B+C)
  - v83_pool_fusion.py : Constituent #2/#5 — Curated 710k pool + 1.2M PubChemLite-2026 + Multi-FPNet + Scale-Matched DreamsFP-D2
                         + 3x Deduplicated Public Scorers + C2MS-v3 + WF-DCA + 105.9M PubChem Tier (incl. 2026 delta/growth)
                         + 47.7M vt0 + 3-Way C2MS-v3 Physics Meta-Gate
  - dreams_model.py    : MIT-licensed self-contained DreaMS + DreamsFP-D2 architecture port
  - v84_priors_uniq.py : Constituent #3 — DocPrior + NP + LOTUS log1p(n_organisms) + Margin-Upgraded UNIQ 1.1
  - v85_frnet_sync.py  : Constituent #4a/b — Fixed Dual-Mode Mass Sync (`A1` timsTOF) + Train-Debiased 5-Layer GINE FRNet
  - v85_analog_net.py  : Constituent #4c — Multi-Source N-1c Precursor-Removed Spectral Analog Networking (`T+A+B+C`)
"""
__version__ = "2026.11.30-v87-v9"
