"""Shared splitting and ranking metrics for the music recommender project.

Use this exact file for SGD, ALS, and baselines so every method is evaluated on
identical folds with identical metric definitions.
"""

import numpy as np
from scipy.sparse import csr_matrix


def _split_entries(coo, is_holdout, shape):
    """Split played entries into train/holdout and drop cold-start holdout items.

    A held-out track that never appears in the training matrix cannot be learned
    by any collaborative-filtering method, so it is excluded from evaluation.
    """
    train = csr_matrix(
        (coo.data[~is_holdout], (coo.row[~is_holdout], coo.col[~is_holdout])),
        shape=shape,
    )

    in_train = np.diff(train.tocsc().indptr) > 0
    keep = is_holdout & in_train[coo.col]
    holdout = csr_matrix(
        (coo.data[keep], (coo.row[keep], coo.col[keep])),
        shape=shape,
    )
    return train, holdout


def split_holdout(matrix, holdout_frac=0.2, seed=0):
    """Randomly hold out a fraction of the observed user-track interactions."""
    if not 0 <= holdout_frac < 1:
        raise ValueError("holdout_frac must be in [0, 1).")

    rng = np.random.default_rng(seed)
    coo = matrix.tocoo()
    mask = rng.random(coo.nnz) < holdout_frac
    return _split_entries(coo, mask, matrix.shape)


def kfold_splits(matrix, n_folds=5, seed=0):
    """Yield user-stratified K-fold (train, test) splits.

    Each user's observed tracks are shuffled and distributed approximately evenly
    across folds. Every observed interaction is assigned to exactly one test fold.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")

    rng = np.random.default_rng(seed)
    csr = matrix.tocsr(copy=True)
    csr.sort_indices()
    coo = csr.tocoo()

    folds = np.empty(coo.nnz, dtype=np.int32)
    for user in range(csr.shape[0]):
        start, end = csr.indptr[user], csr.indptr[user + 1]
        n_user_items = end - start
        if n_user_items == 0:
            continue

        # Random permutation of this user's interactions, then round-robin folds.
        perm = rng.permutation(n_user_items)
        offset = rng.integers(n_folds)
        user_folds = (np.arange(n_user_items) + offset) % n_folds
        folds[start:end] = user_folds[perm]

    for fold in range(n_folds):
        yield _split_entries(coo, folds == fold, matrix.shape)


def popularity_scores(train):
    """Dense score matrix for the global most-played baseline."""
    totals = np.asarray(train.sum(axis=0)).ravel()
    return np.tile(totals, (train.shape[0], 1))


def ranking_metrics(scores, train, holdout, k=10):
    """Return mean Recall@K and NDCG@K across evaluable users.

    Recall@K uses the standard definition:
        (# relevant items in top K) / (# relevant held-out items)

    NDCG@K uses binary relevance and an ideal ranking truncated at K.
    Tracks already seen in ``train`` are never eligible recommendations.
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    if scores.shape != train.shape or holdout.shape != train.shape:
        raise ValueError("scores, train, and holdout must have the same shape.")

    n_items = train.shape[1]
    k_eff = min(k, n_items)
    if k_eff == 0:
        return float("nan"), float("nan")

    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2))
    recalls, ndcgs = [], []

    for user in range(train.shape[0]):
        relevant = holdout[user].indices
        if len(relevant) == 0:
            continue

        user_scores = np.asarray(scores[user], dtype=float).copy()
        user_scores[train[user].indices] = -np.inf

        if k_eff == n_items:
            top_k = np.argsort(-user_scores)[:k_eff]
        else:
            top_k = np.argpartition(-user_scores, k_eff - 1)[:k_eff]
            top_k = top_k[np.argsort(-user_scores[top_k])]

        hits = np.isin(top_k, relevant)
        recall = hits.sum() / len(relevant)

        ideal_len = min(k_eff, len(relevant))
        ideal_dcg = discounts[:ideal_len].sum()
        ndcg = float((hits * discounts).sum() / ideal_dcg) if ideal_dcg > 0 else 0.0

        recalls.append(float(recall))
        ndcgs.append(ndcg)

    if not recalls:
        return float("nan"), float("nan")
    return float(np.mean(recalls)), float(np.mean(ndcgs))
