"""Variant V5: a sentence embedding of the event text, reduced with PCA.

Fit the PCA on training events only (fit_mask), so no information from the
validation or test period leaks into the features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def embed_texts(texts, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                batch_size: int = 64) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=True)


def pca_reduce(emb: np.ndarray, fit_mask, k: int = 8, seed: int = 0):
    """Returns (reduced array, fitted PCA)."""
    from sklearn.decomposition import PCA

    fit_mask = np.asarray(fit_mask, dtype=bool)
    if fit_mask.sum() <= k:
        raise ValueError("need more training rows than components")
    pca = PCA(n_components=k, random_state=seed).fit(emb[fit_mask])
    return pca.transform(emb), pca


def embedding_table(event_ids, reduced: np.ndarray, prefix: str = "emb") -> pd.DataFrame:
    cols = [f"{prefix}_{i + 1}" for i in range(reduced.shape[1])]
    return pd.DataFrame(reduced, index=pd.Index(event_ids, name="event_id"), columns=cols)
