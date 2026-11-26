import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz

DATA_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = DATA_ROOT / 'data' / 'raw' / 'usersha1-artmbid-artname-plays.tsv' # make sure the csv name matches yours
OUTPUT_PATH = DATA_ROOT / 'data' / 'processed' / '360k'

HEADERS = ['user_id', 'artist_id', 'artist_name', 'play_count']

def load_and_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep = '\t',
        names = HEADERS,
        encoding = 'latin-1',
        dtype = {'user_id': 'string', 'artist_id': 'string', 'artist_name': 'string'} 
    )
    df['play_count'] = pd.to_numeric(df['play_count'], errors = 'coerce')
    df = df.dropna(subset = ['user_id', 'artist_name', 'play_count'])
    df = df[df['play_count'] > 0].copy()

    df['user_id'] = df['user_id'].str.strip()
    df['artist_name'] = df['artist_name'].str.strip()
    df = df[(df['user_id'] != '') & (df['artist_name'] != '')]

    agg_play_counts = (
        df.groupby(['user_id', 'artist_name'], as_index=False, sort=False)['play_count']
        .sum()
    )
    return agg_play_counts

def build_user_item_matrix(agg_play_counts: pd.DataFrame):
    user_cat = pd.Categorical(agg_play_counts['user_id']) # pandas categorical object
    artist_cat = pd.Categorical(agg_play_counts['artist_name'])

    rows = np.asarray(user_cat.codes)
    cols = np.asarray(artist_cat.codes)
    entries = agg_play_counts['play_count'].to_numpy(dtype=np.float32)

    matrix = coo_matrix(
        (entries, (rows, cols)),
        shape=(len(user_cat.categories), len(artist_cat.categories)),
        dtype=np.float32,
    ).tocsr()
    matrix.sum_duplicates()

    user_to_idx = {str(u): int(i) for i, u in enumerate(user_cat.categories)}
    artist_to_idx = {str(a): int(i) for i, a in enumerate(artist_cat.categories)}

    return matrix, user_to_idx, artist_to_idx


def main():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    agg_play_counts = load_and_clean_data(RAW_DATA_PATH)
    print(f"{len(agg_play_counts)} loaded...")

    matrix, user_to_idx, artist_to_idx = build_user_item_matrix(agg_play_counts)
    print(f"Matrix shape: {matrix.shape}")
    print(f"Non-zero entries: {matrix.nnz}")
    print(f"# of Users: {len(user_to_idx)}")
    print(f"# of Items (artists): {len(artist_to_idx)}")

    matrix_path = OUTPUT_PATH / 'user_track_matrix.npz'
    save_npz(matrix_path, matrix)
    print(f"Saved matrix to {matrix_path}")

    #update the indices to the numerical mappigns
    with open(OUTPUT_PATH / 'user_to_idx.json', 'w') as f:
        json.dump(user_to_idx, f)

    # track keys are (artist, title) pairs, which JSON can't use as keys, so store them as records
    with open(OUTPUT_PATH / 'track_to_idx.json', 'w') as f:
        json.dump([{'artist': artist, 'track': '', 'idx': idx} for artist, idx in artist_to_idx.items()], f)

    print("Done. Preprocessed data.")


if __name__ == '__main__':
    main()