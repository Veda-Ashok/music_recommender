import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix
from utils.preprocessing_utils import construct_matrix
from baselines import recommend_most_played, recommend_random, recommend_by_similar_listener
from utils.evaluation_utils import generate_split, ranking_metrics, split_holdout, get_baseline_scores

DATA_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = DATA_ROOT / 'data' / 'processed' / 'agg_play_counts.csv'


def main():
    play_counts = pd.read_csv(PROCESSED_DATA_PATH)
    train, test, user_to_idx, track_to_idx = generate_split(play_counts, test_size = 0.2, seed = 42)

    baseline_scores = get_baseline_scores(train, user_to_idx, track_to_idx)

    # baseline evals
    for baseline, scores in baseline_scores.items():
        recall, ndcg = ranking_metrics(scores, train, test, k = 10)
        print(f'{baseline}: Recall@10 = {recall:.4f}, NDCG@10 = {ndcg:.4f}')



if __name__ == '__main__':
    main()