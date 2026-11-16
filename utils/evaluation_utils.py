import numpy as np
from scipy.sparse import csr_matrix

def _split_entries(coo, is_holdout, shape):
    """ Split a COO matrix's entries into (train, holdout), dropping holdout tracks that have no training plays. """

    train = csr_matrix((coo.data[~is_holdout], (coo.row[~is_holdout], coo.col[~is_holdout])), shape = shape)

    # a track with no training plays can't be learned by any collaborative method, so don't score on it
    in_train = np.diff(train.tocsc().indptr) > 0
    keep = is_holdout & in_train[coo.col]
    holdout = csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape = shape)

    return train, holdout


def split_holdout(matrix, holdout_frac = 0.2, seed = 0):
    """ Hold out a random fraction of the played entries, returning (train, holdout) sparse matrices. """

    rng = np.random.default_rng(seed)
    coo = matrix.tocoo()

    return _split_entries(coo, rng.random(coo.nnz) < holdout_frac, matrix.shape)


def kfold_splits(matrix, n_folds = 5, seed = 0):
    """
    Yield (train, test) sparse matrices for each of n_folds folds. Every played entry is in exactly one test fold,
    and each user's tracks are spread evenly across the folds, so every user has about 1 / n_folds of them held out.
    """

    rng = np.random.default_rng(seed)
    csr = matrix.tocsr()
    csr.sort_indices()
    coo = csr.tocoo() # entries grouped by user, in CSR order

    folds = np.empty(coo.nnz, dtype = int)
    for user in range(csr.shape[0]):
        start, end = csr.indptr[user], csr.indptr[user + 1]
        # shuffle the user's tracks and deal them out round robin, starting at a random fold so remainders even out
        folds[start:end] = (rng.permutation(end - start) + rng.integers(n_folds)) % n_folds

    for fold in range(n_folds):
        yield _split_entries(coo, folds == fold, matrix.shape)


def popularity_scores(train):
    """ Score every track by its total plays, which is the most-played baseline for all users. """

    totals = np.asarray(train.sum(axis = 0)).ravel()

    return np.tile(totals, (train.shape[0], 1))


def ranking_metrics(scores, train, holdout, k = 10):
    """ Mean Recall@k and NDCG@k over users, never recommending tracks already seen in train. """

    recalls, ndcgs = [], []
    discounts = 1 / np.log2(np.arange(2, k + 2))

    for user in range(train.shape[0]):
        relevant = holdout[user].indices
        if len(relevant) == 0:
            continue

        user_scores = scores[user].copy()
        user_scores[train[user].indices] = -np.inf
        top_k = np.argpartition(-user_scores, k)[:k]
        top_k = top_k[np.argsort(-user_scores[top_k])]

        hits = np.isin(top_k, relevant)
        ideal = discounts[:min(k, len(relevant))].sum()
        recalls.append(hits.sum() / min(k, len(relevant)))
        ndcgs.append((hits * discounts).sum() / ideal)

    return float(np.mean(recalls)), float(np.mean(ndcgs))
