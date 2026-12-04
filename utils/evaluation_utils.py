import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, coo_matrix
from utils.preprocessing_utils import construct_matrix
from baselines import recommend_most_played, recommend_random, recommend_by_similar_listener

def _split_entries(coo, csr, is_holdout, shape):
    """ Split a COO matrix's entries into (train, holdout), dropping holdout tracks that have no training plays. """

    is_holdout = is_holdout.copy()
    for user in range(shape[0]):
        start, end = csr.indptr[user], csr.indptr[user + 1]
        if start < end and np.all(is_holdout[start:end]): # ensure every user has at least one training interaction
            is_holdout[start] = False

    train = csr_matrix((coo.data[~is_holdout], (coo.row[~is_holdout], coo.col[~is_holdout])), shape = shape)

    # a track with no training plays can't be learned by any collaborative method, so don't score on it
    in_train = np.diff(train.tocsc().indptr) > 0
    keep = is_holdout & in_train[coo.col]
    holdout = csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape = shape)

    return train, holdout


def split_holdout(matrix, holdout_frac = 0.2, seed = 0):
    """ Hold out a random fraction of the played entries, returning (train, holdout) sparse matrices. """

    if not 0 < holdout_frac < 1:
        raise ValueError('Holdout fraction must be between 0 and 1...')
    rng = np.random.default_rng(seed)
    csr = matrix.tocsr(copy = True)
    csr.sum_duplicates() # combine play counts for same song by same user
    csr.eliminate_zeros()
    csr.sort_indices()

    coo = csr.tocoo()

    is_holdout = rng.random(coo.nnz) < holdout_frac

    return _split_entries(coo, csr, is_holdout, csr.shape)


def kfold_splits(matrix, n_folds = 5, seed = 0):
    """
    Yield (train, test) sparse matrices for each of n_folds folds. Every played entry is in exactly one test fold,
    and each user's tracks are spread evenly across the folds, so every user has about 1 / n_folds of them held out.
    """

    if n_folds < 2:
        raise ValueError('Number of folds must be at least 2...')

    rng = np.random.default_rng(seed)
    csr = matrix.tocsr(copy = True)
    csr.sum_duplicates() # combine play counts for same song by same user
    csr.eliminate_zeros()
    csr.sort_indices()

    coo = csr.tocoo() # entries grouped by user, in CSR order

    folds = np.zeros(coo.nnz, dtype = int)
    for user in range(csr.shape[0]):
        start, end = csr.indptr[user], csr.indptr[user + 1] # find where user's interactions begin and end
        num_items = end - start
        if num_items < 2: # in case a user has no tracks
            continue 
        # shuffle the user's tracks and deal them out round robin, starting at a random fold so remainders even out
        folds[start:end] = (rng.permutation(np.arange(num_items)) + rng.integers(n_folds)) % n_folds

    for fold in range(n_folds):
        yield _split_entries(coo, csr, folds == fold, matrix.shape)


def popularity_scores(train):
    """ Score every track by its total plays, which is the most-played baseline for all users. """

    return np.asarray(train.sum(axis = 0)).ravel() # every user willl have the same scores for popularity. just retrun the scores once

def get_baseline_scores(matrix, user_to_idx, track_to_idx, seed = 42, knn_k = 10):
    """ Construcs score matrices for all users for each baseline. """

    m, n = matrix.shape
    pop_scores = popularity_scores(matrix)
    
    def random_batch(start, end):
        random_scores = np.empty((end-start, n))
        for user_idx in range(start, end):
            user = user_ids[user_idx]
            _, rand_scores = recommend_random(matrix, user_to_idx, track_to_idx, user, seed = seed + user_idx) # add i for each user's rec to be random, but also reproducible
            random_scores[user_idx - start] = rand_scores
        return random_scores
    
    def knn_batch(start, end, binary = False):
        knn_scores = np.empty((end - start, n))
        for user_idx in range(start, end):
            user = user_ids[user_idx]
            _, knn = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, user, k = knn_k, binary = binary)
            knn_scores[user_idx - start] = knn
        return knn_scores

    user_ids = [None] * m

    for user, i in user_to_idx.items():
        user_ids[i] = user
    
    return{
        'Most Played' : pop_scores,
        'Random' : random_batch,
        'KNN' : lambda start, end: knn_batch(start, end, binary = False),
        'KNN Binary' : lambda start, end: knn_batch(start, end, binary = True)
    }


def ranking_metrics(scores, train, holdout, k = 10, batch_size = 5):
    """ Mean Recall@k and NDCG@k over users, never recommending tracks already seen in train. """

    if k < 1:
        raise ValueError('k must be positive...')
    
    if batch_size < 1:
        raise ValueError("Batch size must be positive...")

    m, n = train.shape

    if holdout.shape != train.shape:
        raise ValueError("train and holdout must have the same shape...")

    if not callable(scores):
        scores = np.asarray(scores)

        if scores.ndim == 1 and scores.shape[0] != n: # most played
            raise ValueError('1D scores must have one score per track...')
        if scores.ndim == 2 and scores.shape != (m, n):
            raise ValueError('2D scores must have shape (users, tracks)...')
        if scores.ndim not in (1, 2):
            raise ValueError('Scores must be 1D, 2D or callable...')

    recalls, ndcgs = [], []
    discounts = 1 / np.log2(np.arange(2, k + 2))

    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)

        if callable(scores):
            batch_scores = scores(start, end)
        
        elif scores.ndim == 1:
            batch_scores = np.broadcast_to(scores, (end - start, n))
        
        else:
            batch_scores = scores[start:end]
        
        for offset, user in enumerate(range(start, end)):
            relevant = holdout[user].indices

            if len(relevant) == 0:
                continue
            
            user_scores = np.asarray(batch_scores[offset], dtype = np.float64).copy()
            user_scores[train[user].indices] = -np.inf
            candidates = np.flatnonzero(np.isfinite(user_scores))

            if len(candidates) == 0:
                continue
            
            num_recommendations = min(k, len(candidates))

            candidate_scores = user_scores[candidates]
            top_k = np.argpartition(-candidate_scores, num_recommendations - 1)[:num_recommendations]
            top_k = candidates[top_k]
            top_k = top_k[np.argsort(-user_scores[top_k])]

            hits = np.isin(top_k, relevant)
            ideal = discounts[:min(k, len(relevant))].sum()
            recalls.append(hits.sum() / len(relevant))

            actual = (hits * discounts[:num_recommendations]).sum()
            ndcgs.append(actual / ideal)

    if not recalls:
        return 0.0, 0.0
        
    return float(np.mean(recalls)), float(np.mean(ndcgs))