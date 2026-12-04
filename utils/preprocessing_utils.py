import pandas as pd
import numpy as np
from scipy.sparse import coo_matrix

def aggregate_user_play_counts(plays: pd.DataFrame) -> pd.DataFrame:
    """ Aggregate each user's play counts per track, where a track is an (artist, title) pair. """

    required_cols = {'Username', 'Artist', 'Track'}
    existing_cols = set(plays.columns)
    missing_cols = required_cols - existing_cols # check if the required columns exist

    if missing_cols:
        raise ValueError(f"Missing columns {missing_cols}")

    valid_data = plays.dropna(subset = ['Username', 'Artist', 'Track'])

    # different artists often share a title, so the title alone doesn't identify a track
    grouped_data = valid_data.groupby(['Username', 'Artist', 'Track'])
    counts = grouped_data.size().rename('play_count')
    play_counts = counts.reset_index()

    return play_counts


def construct_matrix(play_counts):
    """ Build the sparse user-track matrix. """
    users = sorted(play_counts['Username'].unique())
    track_keys = pd.MultiIndex.from_frame(play_counts[['Artist', 'Track']])
    tracks = sorted(track_keys.unique())
    m = len(users)
    n = len(tracks)

    user_to_idx = {user: i for i, user in enumerate(users)} # map each user and track to a numerical id
    track_to_idx = {track: i for i, track in enumerate(tracks)}


    rows = play_counts['Username'].map(user_to_idx).to_numpy(dtype = np.int32)
    cols = track_keys.map(track_to_idx).to_numpy(dtype = np.int32)
    entries = play_counts['play_count'].to_numpy(dtype = np.float32)

    matrix = coo_matrix((entries, (rows, cols)), shape = (m, n), dtype = np.float32).tocsr()
    matrix.eliminate_zeros() # saves memory

    return matrix, user_to_idx, track_to_idx
