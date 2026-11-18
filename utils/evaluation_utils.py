import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, coo_matrix
from utils.preprocessing_utils import construct_matrix
from baselines import recommend_most_played, recommend_random, recommend_by_similar_listener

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
        num_items = end - start
        if num_items == 0: # in case a user has no tracks
            continue 
        # shuffle the user's tracks and deal them out round robin, starting at a random fold so remainders even out
        folds[start:end] = (rng.permutation(np.arange(num_items)) + rng.integers(n_folds)) % n_folds

    for fold in range(n_folds):
        yield _split_entries(coo, folds == fold, matrix.shape)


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
    
    tracks_in_train = pd.MultiIndex.from_frame(train_data[['Artist', 'Track']]).unique() # unique teacks in training
    tracks_in_test = pd.MultiIndex.from_frame(test_data[['Artist', 'Track']])

    test_data = test_data.loc[tracks_in_test.isin(tracks_in_train)].reset_index(drop = True)

    train_matrix, user_to_idx, track_to_idx = construct_matrix(train_data)
    rows = test_data['Username'].map(user_to_idx).to_numpy()
    track_keys = pd.MultiIndex.from_frame(test_data[['Artist', 'Track']])
    cols = track_keys.map(track_to_idx).to_numpy()
    entries = test_data['play_count'].to_numpy(dtype = np.float32)

    holdout_mat = coo_matrix(
        (entries, (rows, cols)),
        shape = train_matrix.shape,
        dtype = np.float32
    ).tocsr()
        
    return train_matrix, holdout_mat, user_to_idx, track_to_idx # this got a little messy. Might want to clean this up to not need both the dataframe and the matrix

def get_baseline_scores(matrix, user_to_idx, track_to_idx, seed = 42):
    """ Construcs score matrices for all users for each baseline. """

    n, m = matrix.shape
    pop_scores = popularity_scores(matrix)
    random_scores = np.zeros((n, m))
    knn_scores = np.zeros((n, m))
    knn_bin_scores = np.zeros((n, m))

    users = sorted(user_to_idx, key = user_to_idx.get)

    for user in users:
        i = user_to_idx[user]
        
        _, rand_scores = recommend_random(matrix, user_to_idx, track_to_idx, user, seed = seed + i) # add i for each user's rec to be random, but also reproducible
        random_scores[i] = rand_scores

        _, knn = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, user, k = 10, binary = False)
        knn_scores[i] = knn

        _, knn_bin = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, user, k = 10, binary = True)
        knn_bin_scores[i] = knn_bin

    return{
        'Most Played' : pop_scores,
        'Random' : random_scores,
        'KNN' : knn_scores,
        'KNN Binary' : knn_bin_scores
    }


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
        # recalls.append(hits.sum() / min(k, len(relevant))) # should this actually just be / len(relevant)?
        recalls.append(hits.sum() / len(relevant)) # should this actually just be / len(relevant)?
        ndcgs.append((hits * discounts).sum() / ideal)

    return float(np.mean(recalls)), float(np.mean(ndcgs))
