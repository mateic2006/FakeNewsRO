"""
dataset.py — Data Loading, Vocabulary Construction & PyTorch Datasets
=====================================================================
Bachelor's Thesis: Fake News Detection in Romanian
Architecture: Dual-Branch Neural Network (BiLSTM + MLP Fusion)

This module contains:
  1. Vocabulary  — builds a word→index mapping from a corpus of texts.
  2. FakeNewsTextDataset   — Dataset 1 (text-only, no metadata).
  3. FakeNewsContextDataset — Dataset 2 (text + numerical context features).
  4. Helper functions for tokenisation, padding, and feature scaling.

Design decisions are commented inline so they can be cited in the thesis.
"""

import re
import logging
from collections import Counter
from typing import Iterable, List, Dict, Optional, Tuple

import torch
from torch.utils.data import Dataset
import numpy as np

# ---------------------------------------------------------------------------
# Shared multiclass label space (kept in sync with rodbn_transformer.data).
# Sorted alphabetically so the integer assignment is deterministic and
# independent of which dataset's loader runs first.
# ---------------------------------------------------------------------------
MULTICLASS_LABELS: List[str] = [
    "fake_news",
    "misinformation",
    "propaganda",
    "real_news",
    "satire",
]
_MULTICLASS_INDEX = {lab: i for i, lab in enumerate(MULTICLASS_LABELS)}


def encode_labels_binary(labels: Iterable[str], positive_label: str) -> np.ndarray:
    """Map `positive_label` → 1, everything else → 0. Returns int64 array."""
    return np.array(
        [1 if str(lab) == positive_label else 0 for lab in labels],
        dtype=np.int64,
    )


def encode_labels_multiclass(labels: Iterable[str]) -> np.ndarray:
    """Encode using MULTICLASS_LABELS order. Raises ValueError on unknowns."""
    out = []
    for lab in labels:
        key = str(lab)
        if key not in _MULTICLASS_INDEX:
            raise ValueError(
                f"Unknown label {key!r}. Expected one of {MULTICLASS_LABELS}."
            )
        out.append(_MULTICLASS_INDEX[key])
    return np.array(out, dtype=np.int64)

# ---------------------------------------------------------------------------
# Logging setup (visible in VSCode terminal)
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ===========================================================================
# 1.  SIMPLE ROMANIAN TOKENISER
# ===========================================================================
# We deliberately avoid subword tokenisers (BPE/SentencePiece) because the
# thesis goal is to build a model *from scratch*.  The tokeniser:
#   • lowercases text
#   • keeps Romanian diacritics (ă, â, î, ș, ț)
#   • strips punctuation/numbers and splits on whitespace
# For a production system you would use a proper Romanian tokeniser, but this
# is sufficient for a research prototype.

# Regex pattern: keeps Unicode letters (including diacritics) and spaces.
_TOKEN_RE = re.compile(r"[^\w\s]", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """
    Tokenise a Romanian string into a list of lowercase word tokens.

    Steps:
        1. Lowercase the input.
        2. Remove all characters that are not word-characters or whitespace.
        3. Split on whitespace.

    Returns:
        List[str] — e.g. ["aceasta", "este", "o", "știre", "falsă"]
    """
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = _TOKEN_RE.sub(" ", text)
    return text.split()


# ===========================================================================
# 2.  VOCABULARY CLASS
# ===========================================================================
class Vocabulary:
    """
    Builds and stores a word ↔ integer mapping.

    Special tokens
    --------------
    <PAD>  index 0  — used for padding shorter sequences to `max_length`.
    <UNK>  index 1  — used for out-of-vocabulary words at inference time.

    The vocabulary is built from a list of tokenised documents.  Words that
    appear fewer than `min_freq` times are mapped to <UNK>.

    Attributes
    ----------
    word2idx : dict[str, int]
        Mapping from word string to integer index.
    idx2word : dict[int, str]
        Reverse mapping (useful for debugging / attention visualisation).
    vocab_size : int
        Total number of unique tokens including <PAD> and <UNK>.
    """

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(self, min_freq: int = 2, max_vocab: Optional[int] = None):
        """
        Parameters
        ----------
        min_freq : int
            Minimum corpus frequency for a word to receive its own index.
            Words below this threshold are mapped to <UNK>.
        max_vocab : int or None
            If set, keep only the `max_vocab` most frequent words.
        """
        self.min_freq = min_freq
        self.max_vocab = max_vocab
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.vocab_size: int = 0

    def build(self, tokenised_docs: List[List[str]]) -> "Vocabulary":
        """
        Build the vocabulary from a list of already-tokenised documents.

        Parameters
        ----------
        tokenised_docs : list of list of str
            Each inner list is one document's tokens.

        Returns
        -------
        self (for method chaining)
        """
        counter = Counter()
        for doc in tokenised_docs:
            counter.update(doc)

        # ---- Filter by minimum frequency ----
        filtered = {w: c for w, c in counter.items() if c >= self.min_freq}

        # ---- Optionally cap vocabulary size ----
        if self.max_vocab is not None:
            most_common = Counter(filtered).most_common(self.max_vocab)
            filtered = dict(most_common)

        # ---- Assign indices (0 = PAD, 1 = UNK, then alphabetical) ----
        self.word2idx = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
        }
        for idx, word in enumerate(sorted(filtered.keys()), start=2):
            self.word2idx[word] = idx

        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)

        logger.info(
            "Vocabulary built: %d unique tokens (min_freq=%d, max_vocab=%s)",
            self.vocab_size,
            self.min_freq,
            self.max_vocab,
        )
        return self

    def encode(self, tokens: List[str]) -> List[int]:
        """Convert a list of word tokens to a list of integer indices."""
        return [self.word2idx.get(t, self.UNK_IDX) for t in tokens]

    def decode(self, indices: List[int]) -> List[str]:
        """Convert a list of integer indices back to word strings."""
        return [self.idx2word.get(i, self.UNK_TOKEN) for i in indices]


# ===========================================================================
# 3.  PADDING / TRUNCATION HELPER
# ===========================================================================
def pad_or_truncate(sequence: List[int], max_length: int, pad_value: int = 0) -> List[int]:
    """
    Pad (right-side) or truncate a sequence of integer indices.

    Parameters
    ----------
    sequence   : list[int]  — encoded token indices
    max_length : int        — desired fixed length
    pad_value  : int        — index used for padding (default 0 = <PAD>)

    Returns
    -------
    list[int] of exactly `max_length` elements.

    Why right-padding?
    ------------------
    The Bi-LSTM reads the sequence from both directions.  Right-padding is
    the most common convention and is expected by `pack_padded_sequence`
    (if we choose to use it for variable-length batching later).
    """
    if len(sequence) >= max_length:
        return sequence[:max_length]
    return sequence + [pad_value] * (max_length - len(sequence))


# ===========================================================================
# 4.  DATASET 1 — TEXT-ONLY  (e.g. HuggingFace "datanapps/romanian-fake-news")
# ===========================================================================
class FakeNewsTextDataset(Dataset):
    """
    PyTorch Dataset for a text-only fake news corpus.

    Expected raw columns
    --------------------
    • content : str  — the article body text.
    • tag     : str  — class label.  "real_news" → 1 (REAL), anything else → 0 (FAKE).

    This dataset has **no context features**.  During training the model's
    context branch will receive a zero-vector and the fusion layer will
    still concatenate it, but the MLP branch contributes no useful signal.
    An alternative design is to bypass the MLP entirely (see model.py for
    the `context_dim=0` special case).

    Tensor shapes returned by __getitem__
    --------------------------------------
    text_ids : LongTensor  [max_length]          — padded token indices
    context  : FloatTensor [1]                   — dummy zero (no metadata)
    label    : LongTensor  scalar                — 0 or 1
    length   : LongTensor  scalar                — original token count (before padding)
    """

    # Default label mapping: only "real_news" is class 1; everything else is FAKE (0).
    LABEL_MAP = {"real_news": 1}

    def __init__(
        self,
        texts: List[str],
        tags: Optional[List[str]] = None,
        vocab: Optional[Vocabulary] = None,
        max_length: int = 512,
        label_map: Optional[Dict[str, int]] = None,
        labels: Optional[Iterable[int]] = None,
    ):
        """
        Parameters
        ----------
        texts      : list[str]   — raw article bodies
        tags       : list[str] or None
            String labels.  Used together with `label_map` for binary encoding
            (anything not in the map → 0).  Ignored if `labels` is given.
        vocab      : Vocabulary  — pre-built vocabulary object
        max_length : int         — maximum sequence length (tokens)
        label_map  : dict[str,int] or None
            Override the default label mapping.  Anything not in the map is 0.
        labels     : iterable[int] or None
            Pre-encoded integer labels (e.g. produced by
            `encode_labels_multiclass`).  When given, `tags`/`label_map` are
            ignored.
        """
        super().__init__()
        if vocab is None:
            raise ValueError("`vocab` is required")
        if labels is None and tags is None:
            raise ValueError("Either `labels` or `tags` must be provided.")

        self.vocab = vocab
        self.max_length = max_length
        self.label_map = label_map if label_map is not None else self.LABEL_MAP

        # ---- Encode and pad all texts at init time for speed ----
        self.encoded: List[List[int]] = []
        self.lengths: List[int] = []
        self.labels: List[int] = []

        if labels is not None:
            encoded_labels = [int(y) for y in labels]
            if len(encoded_labels) != len(texts):
                raise ValueError(
                    f"texts ({len(texts)}) and labels ({len(encoded_labels)}) length mismatch"
                )
            for text, y in zip(texts, encoded_labels):
                tokens = tokenize(text)
                ids = vocab.encode(tokens)
                self.lengths.append(min(len(ids), max_length))
                self.encoded.append(pad_or_truncate(ids, max_length))
                self.labels.append(y)
        else:
            for text, tag in zip(texts, tags):
                tokens = tokenize(text)
                ids = vocab.encode(tokens)
                self.lengths.append(min(len(ids), max_length))
                self.encoded.append(pad_or_truncate(ids, max_length))
                self.labels.append(self.label_map.get(tag, 0))

        logger.info(
            "FakeNewsTextDataset created: %d samples, max_length=%d",
            len(self.labels),
            max_length,
        )

    # ----- PyTorch Dataset interface -----

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a dictionary so the DataLoader collates into a batch-dict.

        Keys
        ----
        text_ids : shape [max_length]
        context  : shape [1]            ← dummy zero for compatibility
        label    : shape []             ← scalar
        length   : shape []             ← scalar (original unpadded length)
        """
        return {
            "text_ids": torch.tensor(self.encoded[idx], dtype=torch.long),
            # A single-element zero vector: the model will detect context_dim=0
            # or context_dim=1-with-all-zeros and effectively ignore this branch.
            "context": torch.zeros(1, dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "length": torch.tensor(self.lengths[idx], dtype=torch.long),
        }


# ===========================================================================
# 5.  DATASET 2 — TEXT + CONTEXT  (HuggingFace "aiandfriends/FaRoC")
# ===========================================================================
# Numerical columns that will be fed into the MLP (Branch 2).
# These are social-engagement and article-metadata features.
CONTEXT_COLUMNS = [
    "total_shares",
    "total_facebook_shares",
    "twitter_shares",
    "pinterest_shares",
    "total_reddit_engagements",
    "num_words",
    "facebook_comments",
    "facebook_shares",
    "facebook_likes",
    "num_linking_domains",
    "wow_count",
    "love_count",
    "haha_count",
    "sad_count",
    "angry_count",
]


class FakeNewsContextDataset(Dataset):
    """
    PyTorch Dataset for a fake news corpus with textual + numerical features.

    Expected raw columns
    --------------------
    • body           : str   — full article text  (→ Branch 1 / BiLSTM).
    • supernarrative : str   — label.  "Știre reală" → 1 (REAL), else → 0 (FAKE).
    • 15 numerical columns listed in CONTEXT_COLUMNS (→ Branch 2 / MLP).

    Pre-processing
    --------------
    • Missing numerical values are filled with 0.
    • Numerical features are normalised using scikit-learn StandardScaler.
      The scaler must be **fit on the training split only** and then used to
      transform validation/test splits (to avoid data leakage).

    Tensor shapes returned by __getitem__
    --------------------------------------
    text_ids : LongTensor  [max_length]                   — padded token indices
    context  : FloatTensor [len(CONTEXT_COLUMNS)=15]      — scaled metadata vector
    label    : LongTensor  scalar                         — 0 or 1
    length   : LongTensor  scalar                         — original token count
    """

    LABEL_MAP = {"Știre reală": 1}  # Romanian: "Real news" → 1

    def __init__(
        self,
        texts: List[str],
        labels_raw: Optional[List[str]] = None,
        context_matrix: Optional[np.ndarray] = None,
        vocab: Optional[Vocabulary] = None,
        max_length: int = 512,
        label_map: Optional[Dict[str, int]] = None,
        labels: Optional[Iterable[int]] = None,
    ):
        """
        Parameters
        ----------
        texts          : list[str]      — raw article bodies
        labels_raw     : list[str] or None
            String labels.  Used together with `label_map` for binary encoding.
            Ignored if `labels` is given.
        context_matrix : np.ndarray     — shape [N, C], already scaled
        vocab          : Vocabulary
        max_length     : int
        label_map      : dict[str,int] or None
            Override the default label mapping.  Anything not in the map is 0.
        labels         : iterable[int] or None
            Pre-encoded integer labels (e.g. produced by
            `encode_labels_multiclass`).  When given, `labels_raw`/`label_map`
            are ignored.
        """
        super().__init__()
        if vocab is None:
            raise ValueError("`vocab` is required")
        if context_matrix is None:
            raise ValueError("`context_matrix` is required")
        if labels is None and labels_raw is None:
            raise ValueError("Either `labels` or `labels_raw` must be provided.")

        self.vocab = vocab
        self.max_length = max_length
        self.label_map = label_map if label_map is not None else self.LABEL_MAP

        # ---- Encode text ----
        self.encoded: List[List[int]] = []
        self.lengths: List[int] = []
        self.labels: List[int] = []

        if labels is not None:
            encoded_labels = [int(y) for y in labels]
            if len(encoded_labels) != len(texts):
                raise ValueError(
                    f"texts ({len(texts)}) and labels ({len(encoded_labels)}) length mismatch"
                )
            for text, y in zip(texts, encoded_labels):
                tokens = tokenize(text)
                ids = vocab.encode(tokens)
                self.lengths.append(min(len(ids), max_length))
                self.encoded.append(pad_or_truncate(ids, max_length))
                self.labels.append(y)
        else:
            for text, label_str in zip(texts, labels_raw):
                tokens = tokenize(text)
                ids = vocab.encode(tokens)
                self.lengths.append(min(len(ids), max_length))
                self.encoded.append(pad_or_truncate(ids, max_length))
                self.labels.append(self.label_map.get(label_str, 0))

        # ---- Store context features as a float32 numpy array ----
        # context_matrix shape: [N, num_context_features]  (N = number of samples)
        self.context = context_matrix.astype(np.float32)

        logger.info(
            "FakeNewsContextDataset created: %d samples, context_dim=%d, max_length=%d",
            len(self.labels),
            self.context.shape[1],
            max_length,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns
        -------
        dict with keys: text_ids, context, label, length
        """
        return {
            "text_ids": torch.tensor(self.encoded[idx], dtype=torch.long),
            # Context vector — shape [15] (one value per numerical feature)
            "context": torch.tensor(self.context[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "length": torch.tensor(self.lengths[idx], dtype=torch.long),
        }


# ===========================================================================
# 6.  UTILITY: Extract & scale context features from a HuggingFace dataset
# ===========================================================================
def extract_context_features(
    hf_dataset,
    columns: List[str] = CONTEXT_COLUMNS,
    scaler=None,
    fit: bool = False,
) -> Tuple[np.ndarray, object]:
    """
    Pull numerical columns from a HuggingFace Dataset object, fill NaNs, and
    optionally fit+transform (training) or just transform (val/test) with a
    StandardScaler.

    Parameters
    ----------
    hf_dataset : datasets.Dataset
        A split from `datasets.load_dataset(...)`.
    columns : list[str]
        Which numerical columns to extract.
    scaler : sklearn.preprocessing.StandardScaler or None
        Pass an existing scaler for val/test transforms.
    fit : bool
        If True, fit the scaler on this data (use only for train split).

    Returns
    -------
    (matrix, scaler) — matrix shape [N, len(columns)], fitted scaler object.
    """
    from sklearn.preprocessing import StandardScaler

    rows = []
    for col in columns:
        # HuggingFace datasets return lists; convert to numpy.
        vals = np.array(hf_dataset[col], dtype=np.float64)
        # Replace NaN / None with 0 (safe default for engagement counts).
        vals = np.nan_to_num(vals, nan=0.0)
        rows.append(vals)

    # Stack into shape [num_features, N] then transpose to [N, num_features].
    matrix = np.stack(rows, axis=1)  # shape: [N, len(columns)]

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        matrix = scaler.fit_transform(matrix)
    else:
        matrix = scaler.transform(matrix)

    return matrix, scaler


# ===========================================================================
# 7.  UTILITY: Extract & scale context features from a pandas DataFrame
# ===========================================================================
def extract_context_features_df(
    df,
    columns: List[str] = CONTEXT_COLUMNS,
    scaler=None,
    fit: bool = False,
) -> Tuple[np.ndarray, object]:
    """
    Pandas equivalent of `extract_context_features` (which expects a HuggingFace
    Dataset).  Used for Dataset 3 (`mapped_dataset.csv`), which is loaded from a
    local CSV file rather than the Hub.

    NaN values are replaced with 0 (safe default for engagement counts that are
    simply missing from the source).

    Parameters
    ----------
    df : pandas.DataFrame
        Source frame containing at least the requested numerical columns.
    columns : list[str]
        Which numerical columns to extract.
    scaler : sklearn.preprocessing.StandardScaler or None
        Pass an existing scaler for val/test transforms.
    fit : bool
        If True, fit the scaler on this data (use only for the train split).

    Returns
    -------
    (matrix, scaler) — matrix shape [N, len(columns)], fitted scaler object.
    """
    from sklearn.preprocessing import StandardScaler

    # Pull the columns as float64, replacing NaN with 0.
    matrix = df[columns].to_numpy(dtype=np.float64, copy=True)
    matrix = np.nan_to_num(matrix, nan=0.0)

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        matrix = scaler.fit_transform(matrix)
    else:
        matrix = scaler.transform(matrix)

    return matrix, scaler
