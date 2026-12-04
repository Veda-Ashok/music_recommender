import json
import pandas as pd
from pathlib import Path
from scipy.sparse import save_npz
from utils.preprocessing_utils import construct_matrix


DATA_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = DATA_ROOT / 'data' / 'raw' / 'userid-timestamp-artid-artname-traid-traname.tsv' # make sure the csv name matches yours
OUTPUT_PATH = DATA_ROOT / 'data' / 'processed' / '1k'


def load_and_clean_data(tsv_path):
    cols = ['user_id', 'timestamp', 'artist_id', 'artist_name', 'track_id', 'track_name'] 
    df = pd.read_csv(tsv_path, sep='\t', header=None, names=cols, on_bad_lines='skip', dtype = 'string') 

    print(f"Loaded {len(df)} raw interactions...")
    df = df.dropna(subset=['user_id', 'artist_name', 'track_name']) 

    for c in cols:
        if c == 'timestamp' or c == 'artist_id' or c == 'track_id':
            continue
        df[c] = df[c].str.strip()

    df = df[(df['user_id'] != '') & (df['artist_name'] != '') & (df['track_name'] != '')]

    agg_play_counts = (
        df.groupby(['user_id', 'artist_name', 'track_name'], as_index=False, sort = False)
        .size()
        .rename(columns={
            'user_id': 'Username', 
            'artist_name': 'Artist',
            'track_name': 'Track',
            'size': 'play_count',
        })
    )

    print(f"Aggregated interactions: {len(agg_play_counts)}")
    return agg_play_counts


def main():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    agg_play_counts = load_and_clean_data(RAW_DATA_PATH) 
    print(f"{len(agg_play_counts)} loaded...")

    matrix, user_to_idx, track_to_idx = construct_matrix(agg_play_counts)
    print(f"Matrix shape: {matrix.shape}")
    print(f"Non-zero entries: {matrix.nnz}")
    print(f"# of Users: {len(user_to_idx)}")
    print(f"# of Tracks: {len(track_to_idx)}")

    matrix_path = OUTPUT_PATH / 'user_track_matrix.npz'
    save_npz(matrix_path, matrix)
    matrix_memory = (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)

    print(f"Saved matrix to {matrix_path}")
    print(f"Matrix memory: {matrix_memory / (1024**2):.2f} MB")
    

    #update the indices to the numerical mappigns
    with open(OUTPUT_PATH / 'user_to_idx.json', 'w') as f:
        json.dump({str(i): int(j) for i, j in user_to_idx.items()}, f)

    # track keys are (artist, title) pairs, which JSON can't use as keys, so store them as records
    with open(OUTPUT_PATH / 'track_to_idx.json', 'w') as f:
        json.dump(
            [{'artist': artist, 'track': track, 'idx': int(j)} for (artist, track), j in track_to_idx.items()], f)

    agg_play_counts.to_csv(OUTPUT_PATH / 'agg_play_counts.csv', index=False)
    print("Done. Preprocessed data.")


if __name__ == '__main__':
    main()