"""
This module defines some basic baselines for the recommendation system.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import load_npz
from utils.preprocessing_utils import aggregate_user_play_counts, construct_matrix

DATA_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = DATA_ROOT / 'data' / 'processed' / '1k'

def recommend_most_played(matrix, user_to_idx, track_to_idx, user_id, n = 10):
    """ Basic recommender using songs with most plays. """

    if n < 0:
        raise ValueError('n must be non-negative...')
    if user_id not in user_to_idx:
        raise ValueError(f'User {user_id} not found...')

    user_idx = user_to_idx[user_id]

    total_per_track = np.asarray(matrix.sum(axis = 0)).ravel() # just use the user-track matrix indeat of the entire dataframe
    played_songs = matrix[user_idx].indices
    scores = total_per_track.copy()
    scores[played_songs] = -np.inf
    num_recommendations = min(n, np.count_nonzero(np.isfinite(scores))) 
    if num_recommendations == 0:
        return [], scores

    recommendation_idxs = np.argpartition(scores, -num_recommendations)[-num_recommendations:]
    recommendation_idxs = recommendation_idxs[np.argsort(scores[recommendation_idxs])[::-1]]
    idx_to_track = {idx: track for track, idx in track_to_idx.items()}

    recommendations = []

    for i in recommendation_idxs:
        recommendations.append(idx_to_track[i])

    return recommendations, scores

def recommend_random(matrix, user_to_idx, track_to_idx, user_id, n = 10, seed = None):
    """ Random recommendations of songs the user has not yet played. """

    if n < 0:
        raise ValueError('n must be non-negative...')
    if user_id not in user_to_idx:
        raise ValueError(f'User {user_id} not found...')

    rng = np.random.default_rng(seed)

    user_idx = user_to_idx[user_id]

    scores = rng.random(matrix.shape[1])

    played_songs = matrix[user_idx].indices
    scores[played_songs] = -np.inf
    num_recommendations = min(n, np.count_nonzero(np.isfinite(scores))) 
    if num_recommendations == 0:
        return [], scores

    recommendation_idxs = np.argpartition(scores, -num_recommendations)[-num_recommendations:]
    recommendation_idxs = recommendation_idxs[np.argsort(scores[recommendation_idxs])[::-1]]
    idx_to_track = {idx: track for track, idx in track_to_idx.items()}

    recommendations = []

    for i in recommendation_idxs:
        recommendations.append(idx_to_track[i])

    return recommendations, scores

def compute_user_similarity(matrix, user_idx):
    """ Helper function. COmputes cosine similarity between users. """

    user_vec = matrix[user_idx]
    user_norm = np.sqrt(user_vec.multiply(user_vec).sum())

    if user_norm == 0:
        return np.zeros(matrix.shape[0])

    all_user_norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis = 1)).ravel())

    dot_prods = (matrix @ user_vec.T).toarray().ravel()

    denom = user_norm * all_user_norms
    denom = np.where(denom == 0, 1e-10, denom)

    similarity_scores = dot_prods / denom

    similarity_scores[user_idx] = -1.0  # exclude similarity to self

    return similarity_scores

def find_k_nearest_neighbors(similarity_scores, k = 10):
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

    if user_id not in user_to_idx:
        raise ValueError(f'User {user_id} not found...')

    if n == 0:
        scores = np.zeros(matrix.shape[1])
        return [], scores

    usr_trk_mat = matrix.copy()

    if binary:
        usr_trk_mat.data[:] = 1.0

    user_idx = user_to_idx[user_id]

    similarity_scores = compute_user_similarity(usr_trk_mat, user_idx)
    neighbor_idxs = find_k_nearest_neighbors(similarity_scores, k)

    if len(neighbor_idxs) == 0:
        scores = np.zeros(matrix.shape[1])
        return [], scores

    rec_scores = compute_recommendation_scores(usr_trk_mat, similarity_scores, neighbor_idxs)

    played_songs = usr_trk_mat[user_idx].indices
    rec_scores[played_songs] = -np.inf
    

    num_recommendations = min(n, np.count_nonzero(np.isfinite(rec_scores))) 
    if num_recommendations == 0:
        return [], rec_scores

    recommendation_idxs = np.argpartition(rec_scores, -num_recommendations)[-num_recommendations:]
    recommendation_idxs = recommendation_idxs[np.argsort(rec_scores[recommendation_idxs])[::-1]]
    # recommendation_idxs = np.argsort(rec_scores)[::-1][:n]

    # scores = rec_scores.copy()

    idx_to_track = [None] * len(track_to_idx)
    for track, idx in track_to_idx.items():
        idx_to_track[idx] = track

    recommendations = []
    for i in recommendation_idxs:
        recommendations.append(idx_to_track[i]) # allow for zero-score tracks to be recommended?

    return recommendations, rec_scores

def main():
    matrix = load_npz(PROCESSED_DATA_PATH / 'user_track_matrix.npz')
    with open(PROCESSED_DATA_PATH / 'user_to_idx.json') as f:
        user_to_idx = json.load(f)
    with open(PROCESSED_DATA_PATH / 'track_to_idx.json') as f:
        tracks = json.load(f)
    track_to_idx = {(track['artist'], track['track']): track['idx'] for track in tracks}

    user_id = next(iter(user_to_idx))

    most_played, mp_scores = recommend_most_played( matrix, user_to_idx, track_to_idx, user_id, n = 5) # chose a user_id for now
    random_recs, rand_scores = recommend_random( matrix, user_to_idx, track_to_idx, user_id, n = 5, seed = 42)
    neighbor_based_recs, knn_scores = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, user_id, n = 5, k = 3, binary = False)
    neighbor_based_bin_recs, knn_bin_scores = recommend_by_similar_listener(matrix, user_to_idx, track_to_idx, user_id, n = 5, k = 3, binary = True)
    
    print(f'USER: {user_id}')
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