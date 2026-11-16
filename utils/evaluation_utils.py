import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

def split_holdout(matrix, holdout_frac = 0.2, seed = 0):
    """ Hold out a fraction of each user's tracks, returning (train, holdout) sparse matrices. """

    rng = np.random.default_rng(seed)
    coo = matrix.tocoo()
    is_holdout = rng.random(coo.nnz) < holdout_frac

    train = csr_matrix((coo.data[~is_holdout], (coo.row[~is_holdout], coo.col[~is_holdout])), shape = matrix.shape)

    # a track with no training plays can't be learned by any collaborative method, so don't score on it
    in_train = np.diff(train.tocsc().indptr) > 0
    keep = is_holdout & in_train[coo.col]
    holdout = csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape = matrix.shape)

    return train, holdout


def popularity_scores(train):
    """ Score every track by its total plays, which is the most-played baseline for all users. """

    totals = np.asarray(train.sum(axis = 0)).ravel()

    return np.tile(totals, (train.shape[0], 1))

def generate_split(play_counts, test_size = 0.2, seed = 42):
    """ SPlit wach user's playcounts into train and test sets. """

    rng = np.random.default_rng(seed)

    train_split = []
    test_split = []

    for user, group in play_counts.groupby('Username'):
        if len(group) < 2: # if a user have less than 2 songs
            train_split.append(group)
            continue
        
        num_test_points = max(1, int(np.ceil(len(group) * test_size)))
        num_test_points = min(num_test_points, len(group) - 1)

        test_idxs = rng.choice(group.index.to_numpy(), size = num_test_points, replace = False)

        test_split.append(group.loc[test_idxs])
        train_split.append(group.drop(test_idxs))

    train_data = pd.concat(train_split).reset_index(drop = True)

    if test_split:
        test_data = pd.concat(test_split).reset_index(drop = True)
    else:
        test_data = pd.DataFrame(columns = play_counts.columns) # empty df
        
    return train_data, test_data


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
        recalls.append(hits.sum() / min(k, len(relevant))) # should this actually just be / len(relevant)?
        ndcgs.append((hits * discounts).sum() / ideal)

    return float(np.mean(recalls)), float(np.mean(ndcgs))
