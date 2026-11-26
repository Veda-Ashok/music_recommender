"""
This module builds the data preparation pipeline for the Last.fm dataset using the preprocessing utilities defined in preprocessing_utils.py. 
The pipeline aggregates play counts for each somg by a user from the raw data, maps each song and user to a numerical id, and constructs an m (# of users)
by n (# of tracks) matrix where each entry is the playcount for that song by that user.
"""
import json
import pandas as pd
from pathlib import Path
from scipy.sparse import save_npz
from utils.preprocessing_utils import aggregate_user_play_counts, construct_matrix

DATA_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = DATA_ROOT / 'data' / 'raw' / 'Lastfm_data.csv' # make sure the csv name matches yours
OUTPUT_PATH = DATA_ROOT / 'data' / 'processed' / 'kaggle'

def main():
    OUTPUT_PATH.mkdir(parents = True, exist_ok = True)

    plays = pd.read_csv(RAW_DATA_PATH)
    agg_play_counts = aggregate_user_play_counts(plays)
    print(f"{len(plays)} loaded...")
    
    matrix, user_to_idx, track_to_idx = construct_matrix(agg_play_counts)
    print(f"Matrix shape: {matrix.shape}")
    print(f"Non-zero entries: {matrix.nnz}")
    print(f"# of Users: {len(user_to_idx)}")
    print(f"# of Tracks: {len(track_to_idx)}")

    matrix_path = OUTPUT_PATH/'user_track_matrix.npz'
    save_npz(matrix_path, matrix)
    print(f"Saved matrix to {matrix_path}")

    #update the indices to the numerical mappigns
    with open(OUTPUT_PATH/'user_to_idx.json', 'w') as f:
        json.dump({str(i): int(j) for i, j in user_to_idx.items()}, f)

    # track keys are (artist, title) pairs, which JSON can't use as keys, so store them as records
    with open(OUTPUT_PATH/'track_to_idx.json', 'w') as f:
        json.dump([{'artist': artist, 'track': track, 'idx': int(j)} for (artist, track), j in track_to_idx.items()], f)

    agg_play_counts.to_csv(OUTPUT_PATH/'agg_play_counts.csv', index = False)

    print(f"Done. Preprocessed data.")

if __name__ == '__main__':
    main()