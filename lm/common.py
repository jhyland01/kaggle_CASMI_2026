"""Shared constants/helpers for LM data prep + training (must match the Kaggle notebooks)."""
import hashlib
import re

REGEX_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\%[0-9]{2}|[0-9])"
TOKEN_RE = re.compile(REGEX_PATTERN)
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3
NP_VAL_LIB = "enveda-np-examples"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COCONUT_URL = "https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv_lite-10-2026.zip"
MAX_TARGET_TOKENS = 150   # SMILES tokens (BOS/EOS excluded)
MAX_LEN = 160             # positional capacity of the decoder


def key_hash(k) -> float:
    """Identical to the main notebook's fixed-validation hash."""
    return int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def tokenize(s):
    return TOKEN_RE.findall(s)

