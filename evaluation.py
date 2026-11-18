import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix
from utils.preprocessing_utils import construct_matrix
from baselines import recommend_most_played, recommend_random, recommend_by_similar_listener
from utils.evaluation_utils import generate_split, ranking_metrics, split_holdout, get_baseline_scores, kfold_splits
from sgd import MatrixFactorizationSGD

DATA_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = DATA_ROOT / 'data' / 'processed' / 'agg_play_counts.csv'

# results label -> MatrixFactorizationSGD loss
SGD_LOSSES = {'SGD MF (paper loss)': 'paper', 'SGD MF (sampled loss)': 'sampled'}

def k_fold_eval(matrix, user_to_idx, track_to_idx, num_folds = 5, k = 10, seed = 42):
    """ Runs k-fold cross validation for all algorithms and baselines using same splits. """

    results = {
        'Most Played': [],
        'Random': [],
        'KNN': [],
        'KNN Binary': [],
        **{name: [] for name in SGD_LOSSES}
    }

    first_history = {} # first fold's training history for each SGD loss

    for fold, (train_val, test) in enumerate(kfold_splits(matrix, n_folds = num_folds, seed = seed)):
        print(f'\nFold {fold + 1}/{num_folds}')
        train, val = split_holdout(train_val, holdout_frac = 0.1, seed = seed + 100 + fold)

        for name, loss in SGD_LOSSES.items():
            model = MatrixFactorizationSGD(loss = loss, seed = seed + fold)
            model.fit(train, val = val, k = k) # train and val
            first_history.setdefault(name, model.history)
            best_epoch = max(model.history, key = lambda x: x['val_ndcg'])['epoch']
            print(f'Best {name} epoch: {best_epoch}')

            final_model = MatrixFactorizationSGD(loss = loss, seed = seed + fold)
            final_model.fit(train_val, n_epochs = best_epoch) # full train
            sgd_scores = final_model.predict()

            recall, ndcg = ranking_metrics(sgd_scores, train_val, test, k = k)
            results[name].append((recall, ndcg))

        baseline_scores = get_baseline_scores(train_val, user_to_idx, track_to_idx, seed = seed + fold)
        for baseline, scores in baseline_scores.items():
            recall, ndcg = ranking_metrics(scores, train_val, test, k = k)
            results[baseline].append((recall, ndcg))

    results = {alg: np.array(scores) for alg, scores in results.items()}
    
    return results, first_history
       

def main():
    play_counts = pd.read_csv(PROCESSED_DATA_PATH)
    matrix, user_to_idx, track_to_idx = construct_matrix(play_counts)

    results, history = k_fold_eval(matrix, user_to_idx, track_to_idx, num_folds = 5, k = 10, seed = 42)

    print(f'\n{"=" * 55}')
    print(f'{"=" * 55}')

    for alg, scores in results.items():
        avg_recall = scores[:, 0].mean()
        avg_ndcg = scores[:, 1].mean()
    
        print(f'\n{alg}')
        print(f'Recall@10: {avg_recall:.4f}')
        print(f'NDCG@10: {avg_ndcg:.4f}')


if __name__ == '__main__':
    main()