"""Five-fold evaluation for baselines, both SGD losses, and both ALS models.

Merges develop's two SGD variants (paper vs sampled) with the ALS branch's
shared splits, .npz matrix, NDCG checkpointing, and runtime reporting.

Requires develop's ``sgd.py`` (``MatrixFactorizationSGD(loss=...)``).
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from als import MatrixFactorizationALSSGDObjective
from als_paper_loss import MatrixFactorizationALSHKV
from sgd import MatrixFactorizationSGD
from utils.evaluation_utils import get_baseline_scores, kfold_splits, ranking_metrics, split_holdout

DATA_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = DATA_ROOT / 'data' / 'processed'
MATRIX_PATH = PROCESSED_DIR / 'user_track_matrix.npz'
USER_IDX_PATH = PROCESSED_DIR / 'user_to_idx.json'
TRACK_IDX_PATH = PROCESSED_DIR / 'track_to_idx.json'

# Native budgets stay on each model: paper SGD 300, sampled SGD 30, ALS 15.
# Pairings: paper SGD <-> HKV ALS, sampled SGD <-> ALS (SGD-style objective).
MF_MODELS = (
    (
        'SGD MF (paper loss)',
        lambda seed: MatrixFactorizationSGD(loss='paper', seed=seed),
    ),
    (
        'HKV ALS',
        lambda seed: MatrixFactorizationALSHKV(seed=seed),
    ),
    (
        'SGD MF (sampled loss)',
        lambda seed: MatrixFactorizationSGD(loss='sampled', seed=seed),
    ),
    (
        'ALS (SGD-style objective)',
        lambda seed: MatrixFactorizationALSSGDObjective(seed=seed),
    ),
)


def load_processed():
    """Load the same play-count matrix the SGD/ALS scripts train on."""
    matrix = load_npz(MATRIX_PATH)
    with open(USER_IDX_PATH) as f:
        user_to_idx = {user: int(idx) for user, idx in json.load(f).items()}
    with open(TRACK_IDX_PATH) as f:
        track_to_idx = {
            (row['artist'], row['track']): int(row['idx']) for row in json.load(f)
        }
    return matrix, user_to_idx, track_to_idx


def _fit_and_score(factory, train, val, train_val, test, k, seed):
    """Select the best validation-NDCG epoch, then refit on all non-test data."""
    model = factory(seed)
    # Run the full native budget (no early stop) so history contains every step.
    model.fit(train, val=val, k=k, patience=None)
    best_epoch = max(model.history, key=lambda x: x['val_ndcg'])['epoch']
    print(f'Best epoch: {best_epoch}')

    final_model = factory(seed)
    t0 = perf_counter()
    final_model.fit(train_val, n_epochs=best_epoch, patience=None)
    runtime = perf_counter() - t0

    recall, ndcg = ranking_metrics(final_model.predict(), train_val, test, k=k)
    return {
        'recall': recall,
        'ndcg': ndcg,
        'best_epoch': best_epoch,
        'runtime_sec': runtime,
    }, model.history


def k_fold_eval(matrix, user_to_idx, track_to_idx, num_folds=5, k=10, seed=42):
    """Run k-fold cross validation for all algorithms on identical splits."""
    results = {
        'Most Played': [],
        'Random': [],
        'KNN': [],
        'KNN Binary': [],
    }
    results.update({name: [] for name, _factory in MF_MODELS})
    first_history = None

    for fold, (train_val, test) in enumerate(
        kfold_splits(matrix, n_folds=num_folds, seed=seed)
    ):
        print(f'\nFold {fold + 1}/{num_folds}')
        train, val = split_holdout(
            train_val, holdout_frac=0.1, seed=seed + 100 + fold
        )

        for name, factory in MF_MODELS:
            print(name)
            row, history = _fit_and_score(
                factory, train, val, train_val, test, k, seed + fold
            )
            if first_history is None:
                first_history = history
            results[name].append(row)
            print(
                f'{name}: NDCG@{k} {row["ndcg"]:.4f}, Recall@{k} {row["recall"]:.4f}, '
                f'best step {row["best_epoch"]}, refit {row["runtime_sec"]:.2f}s'
            )

        baseline_scores = get_baseline_scores(
            train_val, user_to_idx, track_to_idx, seed=seed + fold
        )
        for baseline, scores in baseline_scores.items():
            recall, ndcg = ranking_metrics(scores, train_val, test, k=k)
            results[baseline].append({'recall': recall, 'ndcg': ndcg})
            print(f'{baseline}: NDCG@{k} {ndcg:.4f}, Recall@{k} {recall:.4f}')

    return results, first_history


def _mean_std(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return values.mean(), float('nan')
    return values.mean(), values.std(ddof=1)


def summarize(results, k=10):
    print(f'\n{"=" * 55}')
    print('FIVE-FOLD SUMMARY (primary metric: NDCG@10)')
    print(f'{"=" * 55}')

    for alg, rows in results.items():
        ndcg_mean, ndcg_std = _mean_std([row['ndcg'] for row in rows])
        recall_mean, recall_std = _mean_std([row['recall'] for row in rows])
        print(f'\n{alg}')
        print(f'NDCG@{k}:  {ndcg_mean:.4f} ± {ndcg_std:.4f}')
        print(f'Recall@{k}: {recall_mean:.4f} ± {recall_std:.4f}')
        if 'best_epoch' in rows[0]:
            step_mean, step_std = _mean_std([row['best_epoch'] for row in rows])
            time_mean, time_std = _mean_std([row['runtime_sec'] for row in rows])
            print(f'Best step: {step_mean:.1f} ± {step_std:.1f}')
            print(f'Refit time: {time_mean:.2f} ± {time_std:.2f} s')


def main():
    matrix, user_to_idx, track_to_idx = load_processed()
    print(f'Matrix shape: {matrix.shape}; nonzeros: {matrix.nnz}')

    results, _history = k_fold_eval(
        matrix, user_to_idx, track_to_idx, num_folds=5, k=10, seed=42
    )
    summarize(results)


if __name__ == '__main__':
    main()
