"""
This module defines some basic baselines for the recommendation system.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from utils.preprocessing_utils import aggregate_user_play_counts, construct_matrix

DATA_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = DATA_ROOT / 'data' / 'processed' / 'agg_play_counts.csv'

def recommend_most_played(play_counts, track_to_idx, user_id, n = 10):
    """ Basic recommender using songs with most plays. """

    if n < 0:
        raise ValueError('n must be non-negative...')
    if user_id not in play_counts['Username'].values:
        raise ValueError(f'User {user_id} not found...')

    grouped_data = play_counts.groupby(['Artist', 'Track'])['play_count']
    total_per_track = grouped_data.sum()
    track_order = sorted(track_to_idx, key = track_to_idx.get)
    scores = total_per_track.reindex(pd.MultiIndex.from_tuples(track_order, names = ['Artist', 'Track']), fill_value = 0).sort_values(ascending = False)

    played_songs = set(play_counts.loc[play_counts['Username'] == user_id, ['Artist', 'Track']].itertuples(index = False, name = None))
    recommendations = []
    for song in scores.index:
        if song not in played_songs:
            recommendations.append(song)

    return recommendations[:n], scores

def recommend_random(play_counts, track_to_idx, user_id, n = 10, seed = None):
    """ Random recommendations of songs the user has not yet played. """

    if n < 0:
        raise ValueError('n must be non-negative...')
    if user_id not in play_counts['Username'].values:
        raise ValueError(f'User {user_id} not found...')

    rng = np.random.default_rng(seed)

    track_order = sorted(track_to_idx, key = track_to_idx.get)

    scores = pd.Series(rng.random(len(track_order)), index = pd.MultiIndex.from_tuples(track_order, names = ['Artist', 'Track']), name = 'random_score')

    played_songs = set(play_counts.loc[play_counts['Username'] == user_id, ['Artist', 'Track']].itertuples(index = False, name = None))
    unheard_songs = []
    for song in track_order:
        if song not in played_songs:
            unheard_songs.append(song)
    
    if len(unheard_songs) == 0:
        return [], scores
    
    n = min(n, len(unheard_songs)) # in case n is greater than number of unheard songs

    recommendations = sorted(unheard_songs, key = lambda x: scores.loc[x], reverse = True)[:n]
    
    return recommendations, scores

def compute_user_similarity(matrix, user_id):
    """ Helper function. COmputes cosine similarity between users. """

    user_vec = matrix[user_id]
    user_norm = np.sqrt(user_vec.multiply(user_vec).sum())

    if user_norm == 0:
        return np.zeros(matrix.shape[0])

    all_user_norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis = 1)).ravel())

    dot_prods = (matrix @ user_vec.T).toarray().ravel()

    denom = user_norm * all_user_norms
    denom = np.where(denom == 0, 1e-10, denom)

    similarity_scores = dot_prods / denom

    similarity_scores[user_id] = -1.0  # exclude similarity to self

    return similarity_scores

def find_k_nearest_neighbors(similarity_scores, user_id, k = 10):
    """ KNN based on user similarities. """

    if k < 1:
        raise ValueError('k must be positive...')

    neighbors = np.flatnonzero(similarity_scores > 0)
    if len(neighbors) == 0:
        return np.array([], dtype = int)
    
    k = min(k, len(neighbors))
    neighbor_idxs = neighbors[np.argsort(similarity_scores[neighbors])[-k:]] # is there a better way to do this? soring might take a while for large datasets, but maybe this is sufficient for the scope of this project.

    return neighbor_idxs

def compute_recommendation_scores(matrix, similarity_scores, neighbor_idxs):
    """ Calculate scores for songs based on similar users. """

    neighbor_matrix = matrix[neighbor_idxs]
    neighbor_similarity_scores = similarity_scores[neighbor_idxs]
    rec_scores = np.asarray(neighbor_matrix.T @ neighbor_similarity_scores).ravel()

    return rec_scores

def recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, user_id, n = 10, k = 10, binary = False):
    """ Recommends songs based on listeners with similar listening patterns."""

    if n < 0:
        raise ValueError('n must be non-negative...')
    
    if k < 1:
        raise ValueError('k must be positive...')

    if n == 0:
        scores = pd.Series(np.zeros(matrix.shape[1]), index = pd.MultiIndex.from_tuples([track for track, i in sorted(track_to_idx.items(), key = lambda x: x[1])], names = ['Artist', 'Track']), name = 'knn_score')
        return [], scores

    usr_trk_mat = matrix.copy()

    if binary:
        usr_trk_mat.data[:] = 1.0
   
    if user_id not in user_to_idx:
        raise ValueError(f'User {user_id} not found...')

    user_idx = user_to_idx[user_id]

    similarity_scores = compute_user_similarity(usr_trk_mat, user_idx)
    neighbor_idxs = find_k_nearest_neighbors(similarity_scores, user_idx, k)

    if len(neighbor_idxs) == 0:
        scores = pd.Series(np.zeros(matrix.shape[1]), index = pd.MultiIndex.from_tuples([track for track, i in sorted(track_to_idx.items(), key = lambda x: x[1])], names = ['Artist', 'Track']), name = 'knn_score')
        return [], scores

    rec_scores = compute_recommendation_scores(usr_trk_mat, similarity_scores, neighbor_idxs)

    played_songs = usr_trk_mat[user_idx].indices
    rec_scores[played_songs] = -np.inf

    recommendation_idxs = np.argsort(rec_scores)[::-1][:n]

    scores = pd.Series(rec_scores.copy(), index = pd.MultiIndex.from_tuples([track for track, i in sorted(track_to_idx.items(), key = lambda x: x[1])], names = ['Artist', 'Track']), name = 'knn_score')

    idx_to_track = {idx: track for track, idx in track_to_idx.items()}

    recommendations = []
    for i in recommendation_idxs:
        recommendations.append(idx_to_track[i]) # allow for zero-score tracks to be recommended?

    return recommendations, scores

def main():
    play_counts = pd.read_csv(PROCESSED_DATA_PATH)
    matrix, user_to_idx, track_to_idx = construct_matrix(play_counts)

    most_played, mp_scores = recommend_most_played(play_counts, track_to_idx, 'Babs_05', n = 5) # chose a user_id for now
    random_recs, rand_scores = recommend_random(play_counts, track_to_idx, 'Babs_05', n = 5, seed = 42)
    neighbor_based_recs, knn_scores = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, 'Babs_05', n = 5, k = 3, binary = False)
    neighbor_based_bin_recs, knn_bin_scores = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, 'Babs_05', n = 5, k = 3, binary = True)
    
    print(f'\n{"=" * 55}')
    print(f'{"=" * 55}')

    print(f'Most Played:')
    for artist, song in most_played:
        print(f'{artist:<35} | {song}' )
    print()
    print(f'Random:')
    for artist, song in random_recs:
        print(f'{artist:<35} | {song}')
    print()
    print(f'KNN:')
    for artist, song in neighbor_based_recs:
        print(f'{artist:<35} | {song}')
    print()
    print(f'KNN Binary:')
    for artist, song in neighbor_based_bin_recs:
        print(f'{artist:<35} | {song}')


if __name__ == '__main__':
    main()