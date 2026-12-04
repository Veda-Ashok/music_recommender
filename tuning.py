"""Hyperparameter tuning with nested k-fold CV on a random sample of the Last.fm 1k play matrix.

Training on all 4.6M plays for every grid point is too slow, so this draws a random sample (N play records or N users)
and runs nested cross validation on it:

    for each outer fold (outer_train, outer_test):
        for each config in the grid:
            for each inner fold (inner_train, inner_val) of outer_train:
                fit on inner_train, score NDCG@n on inner_val
        best config = highest mean inner NDCG
        refit the best config on outer_train, score on outer_test

The outer test scores estimate how well the whole tuning procedure generalizes; the configs chosen per outer fold
show how stable the choice is.

    python3 tuning.py --samples 50000                           # 50k random play records, every model
    python3 tuning.py --samples 100 --sample-unit users         # 100 random users with all their plays
    python3 tuning.py --samples 20000 --models sgd --outer-folds 3 --inner-folds 2
"""

import argparse
import itertools
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from als_paper_loss_memory_efficient import MatrixFactorizationALSHKV
from evaluation import _fmt, load_processed, print_table
from sgd_memory_efficient import MatrixFactorizationSGD
from utils.evaluation_utils import get_baseline_scores, kfold_splits, popularity_scores, ranking_metrics

RESULTS_DIR = Path(__file__).resolve().parent / 'results' / 'tuning'

# The search space. Every list is one axis of the grid; add values to tune more. FOCUS axes (confidence alpha and the
# SGD step size) have many values; every other axis holds only its current default for now.
CONFIDENCE_GRID = {
    'alpha': [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0],  # FOCUS: c_ui = 1 + alpha log(1 + r_ui / epsilon)
    'epsilon': [1.0],
}
# n is the top-n cutoff for Recall@n / NDCG@n. NDCG at different cutoffs isn't directly comparable, so if this ever gets
# more than one value, read the per-config table rather than trusting the automatic choice across n values.
RECOMMENDATION_GRID = {'n': [10]}
MODEL_GRIDS = {
    'sgd': {
        **CONFIDENCE_GRID,
        'learning_rate': [1e-4, 3e-4, 1e-3, 3e-3],  # FOCUS: step size
        'n_epochs': [300],
        'n_factors': [8],
        **RECOMMENDATION_GRID,
    },
    'als': {
        **CONFIDENCE_GRID,
        'reg': [30.0],  # ALS solves each step exactly, so there is no step size; reg is its regularizer
        'n_epochs': [15],  # sweeps
        'n_factors': [8],
        **RECOMMENDATION_GRID,
    },
    'knn': {
        'k': [10],  # neighbors
        **RECOMMENDATION_GRID,
    },
}
MODEL_NAMES = {'sgd': 'SGD MF (paper loss)', 'als': 'HKV ALS', 'knn': 'KNN'}


def expand_grid(model):
    """Every combination of the model's grid axes, as a list of config dicts."""
    grid = MODEL_GRIDS[model]
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def varying_keys(model):
    """Grid axes with more than one value, which are the ones worth showing in tables."""
    keys = [key for key, values in MODEL_GRIDS[model].items() if len(values) > 1]
    return keys or list(MODEL_GRIDS[model])


def _compact(matrix, user_to_idx, track_to_idx):
    """Drop users and tracks with no plays, remapping both index dicts to the new row and column numbers."""
    matrix = matrix.tocsr()
    rows = np.flatnonzero(np.diff(matrix.indptr) > 0)
    cols = np.flatnonzero(np.diff(matrix.tocsc().indptr) > 0)
    matrix = matrix[rows][:, cols].tocsr()
    matrix.sort_indices()

    new_row = {int(old): new for new, old in enumerate(rows)}
    new_col = {int(old): new for new, old in enumerate(cols)}
    user_to_idx = {user: new_row[idx] for user, idx in user_to_idx.items() if idx in new_row}
    track_to_idx = {track: new_col[idx] for track, idx in track_to_idx.items() if idx in new_col}
    return matrix, user_to_idx, track_to_idx


def sample_data(matrix, user_to_idx, track_to_idx, n_samples, unit='plays', seed=42):
    """A random sample of the play matrix: n_samples play records, or n_samples users with all of their plays."""
    rng = np.random.default_rng(seed)
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()

    if unit == 'plays':
        if not 0 < n_samples <= csr.nnz:
            raise ValueError(f'--samples must be between 1 and {csr.nnz} play records, got {n_samples}')
        coo = csr.tocoo()
        keep = rng.choice(coo.nnz, size=n_samples, replace=False)
        sample = csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=csr.shape)
    elif unit == 'users':
        played = np.flatnonzero(np.diff(csr.indptr) > 0)
        if not 0 < n_samples <= len(played):
            raise ValueError(f'--samples must be between 1 and {len(played)} users, got {n_samples}')
        users = np.sort(rng.choice(played, size=n_samples, replace=False))
        mask = np.zeros(csr.shape[0], dtype=bool)
        mask[users] = True
        coo = csr.tocoo()
        keep = mask[coo.row]
        sample = csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=csr.shape)
    else:
        raise ValueError(f"unit must be 'plays' or 'users', got {unit!r}")

    return _compact(sample, user_to_idx, track_to_idx)


def fit_and_score(model, config, train, holdout, user_to_idx, track_to_idx, seed):
    """Fit one config on train and return (recall, ndcg, seconds). A diverged SGD run scores (nan, -inf)."""
    t0 = perf_counter()
    if model == 'sgd':
        mf = MatrixFactorizationSGD(
            loss='paper', n_factors=config['n_factors'], learning_rate=config['learning_rate'],
            alpha=config['alpha'], epsilon=config['epsilon'], seed=seed,
        )
        try:
            mf.fit(train, n_epochs=config['n_epochs'], patience=None, verbose=False)
        except FloatingPointError:
            return float('nan'), -math.inf, perf_counter() - t0
        scores = mf.predict
    elif model == 'als':
        mf = MatrixFactorizationALSHKV(
            n_factors=config['n_factors'], reg=config['reg'], alpha=config['alpha'], epsilon=config['epsilon'],
            seed=seed,
        )
        mf.fit(train, n_epochs=config['n_epochs'], verbose=False)
        scores = mf.predict
    elif model == 'knn':
        scores = get_baseline_scores(train, user_to_idx, track_to_idx, seed=seed, knn_k=config['k'])['KNN']
    else:
        raise ValueError(f'unknown model {model!r}')

    recall, ndcg = ranking_metrics(scores, train, holdout, k=config['n'], batch_size=64)
    return recall, ndcg, perf_counter() - t0


def _config_label(model, config):
    return ', '.join(f'{key}={config[key]:g}' for key in varying_keys(model))


# Per-worker state, set once per pool by _init_worker so the inner splits and index dicts aren't re-sent per task.
_WORKER = {}


def _init_worker(splits, user_to_idx, track_to_idx, limit_threads):
    _WORKER.update(splits=splits, user_to_idx=user_to_idx, track_to_idx=track_to_idx)
    if limit_threads:
        # one BLAS thread per worker, so N workers don't each start N threads and fight over the cores
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except ImportError:
            pass


def _run_fit(model, config, split, seed):
    """Worker task: split is an index into the worker's inner splits, or an explicit (train, holdout) pair."""
    train, holdout = _WORKER['splits'][split] if isinstance(split, int) else split
    return fit_and_score(model, config, train, holdout, _WORKER['user_to_idx'], _WORKER['track_to_idx'], seed)


def _run_all(tasks, pool, label=None):
    """Run (model, config, split, seed) tasks, in the pool if there is one; results come back in task order."""
    if pool is None:
        return [_run_fit(*task) for task in tasks]
    futures = {pool.submit(_run_fit, *task): idx for idx, task in enumerate(tasks)}
    out = [None] * len(tasks)
    for done, future in enumerate(as_completed(futures), 1):
        out[futures[future]] = future.result()
        if label and (done % max(1, len(tasks) // 10) == 0 or done == len(tasks)):
            print(f'  {label}: {done}/{len(tasks)} fits done', flush=True)
    return out


def nested_cv(sample, user_to_idx, track_to_idx, models, outer_folds=5, inner_folds=3, seed=42, jobs=1):
    """Nested CV for each model. Returns {model: [one record per outer fold]} and the reference baselines' scores.

    With jobs > 1, every (model, config, inner fold) fit of an outer fold runs in parallel worker processes, and the
    per-model refits on the outer split run in parallel after that. Every fit keeps the seed it had when run serially,
    so the results don't depend on jobs.
    """
    grids = {model: expand_grid(model) for model in models}
    results = {model: [] for model in models}
    reference = {'Most Played': [], 'Random': []}

    for fold, (outer_train, outer_test) in enumerate(kfold_splits(sample, n_folds=outer_folds, seed=seed)):
        print(f'\n=== Outer fold {fold + 1}/{outer_folds} '
              f'(train {outer_train.nnz} plays, test {outer_test.nnz} plays) ===', flush=True)
        inner_splits = list(kfold_splits(outer_train, n_folds=inner_folds, seed=seed + 1000 + fold))

        tasks = [(model, config, i, seed + fold * 100 + i)
                 for model in models for config in grids[model] for i in range(len(inner_splits))]
        if jobs > 1:
            pool = ProcessPoolExecutor(
                max_workers=jobs, initializer=_init_worker,
                initargs=(inner_splits, user_to_idx, track_to_idx, True),
            )
        else:
            pool = None
            _init_worker(inner_splits, user_to_idx, track_to_idx, False)

        try:
            inner_results = iter(_run_all(tasks, pool, label=f'Fold {fold + 1} inner CV'))
            inner_by_model = {}
            for model in models:
                configs = grids[model]
                inner = []  # one row per config: its score on every inner fold
                for c, config in enumerate(configs):
                    recalls, ndcgs, secs = map(list, zip(*(next(inner_results) for _ in inner_splits)))
                    mean_ndcg = float(np.mean(ndcgs))
                    inner.append({'config': config, 'ndcg': ndcgs, 'recall': recalls, 'mean_ndcg': mean_ndcg,
                                  'seconds': secs})
                    shown = 'diverged' if not np.isfinite(mean_ndcg) else f'{mean_ndcg:.4f}'
                    print(f'  {MODEL_NAMES[model]} [{c + 1}/{len(configs)}] {_config_label(model, config)}: '
                          f'inner NDCG@{config["n"]} {shown} ({sum(secs):.1f}s)')
                inner_by_model[model] = inner

            best_by_model = {model: max(inner, key=lambda row: row['mean_ndcg'])
                             for model, inner in inner_by_model.items()}
            refit_models = [m for m in models if np.isfinite(best_by_model[m]['mean_ndcg'])]
            refits = dict(zip(refit_models, _run_all(
                [(m, best_by_model[m]['config'], (outer_train, outer_test), seed + fold) for m in refit_models],
                pool,
            )))
        finally:
            if pool is not None:
                pool.shutdown()

        for model in models:
            inner, best = inner_by_model[model], best_by_model[model]
            if model not in refits:
                print(f'  {MODEL_NAMES[model]}: every config diverged; skipping the outer test for this fold')
                test_recall, test_ndcg, test_sec = float('nan'), -math.inf, 0.0
            else:
                test_recall, test_ndcg, test_sec = refits[model]
            results[model].append({
                'fold': fold + 1, 'inner': inner, 'best_config': best['config'],
                'best_inner_ndcg': best['mean_ndcg'], 'test_ndcg': test_ndcg, 'test_recall': test_recall,
                'refit_sec': test_sec,
            })
            print(f'  -> {MODEL_NAMES[model]} picks {_config_label(model, best["config"])} '
                  f'(inner NDCG {best["mean_ndcg"]:.4f}); outer test NDCG {test_ndcg:.4f}, Recall {test_recall:.4f}')

        # untuned reference baselines on the same outer split, at the first n in the grid
        n = RECOMMENDATION_GRID['n'][0]
        baseline = get_baseline_scores(outer_train, user_to_idx, track_to_idx, seed=seed + fold)
        for name, scores in (('Most Played', popularity_scores(outer_train)), ('Random', baseline['Random'])):
            recall, ndcg = ranking_metrics(scores, outer_train, outer_test, k=n, batch_size=64)
            reference[name].append({'fold': fold + 1, 'test_ndcg': ndcg, 'test_recall': recall})
        print(f'  Reference: Most Played NDCG {reference["Most Played"][-1]["test_ndcg"]:.4f}, '
              f'Random NDCG {reference["Random"][-1]["test_ndcg"]:.4f}')

    return results, reference


def summarize(results, reference):
    n = RECOMMENDATION_GRID['n'][0]
    for model, folds in results.items():
        # mean inner NDCG per config, then mean ± std of that over outer folds
        rows = []
        for c, row in enumerate(folds[0]['inner']):
            per_fold = [fold['inner'][c]['mean_ndcg'] for fold in folds]
            chosen = sum(fold['best_config'] == row['config'] for fold in folds)
            label = [f'{row["config"][key]:g}' for key in varying_keys(model)]
            score = 'diverged' if not all(np.isfinite(per_fold)) else _fmt(per_fold, '.4f')
            rows.append(label + [score, chosen])
        print_table(
            f'{MODEL_NAMES[model]}: MEAN INNER-CV NDCG@{n} PER CONFIG (mean ± std over outer folds)',
            varying_keys(model) + [f'Inner NDCG@{n}', 'Times chosen'], rows,
        )

        print_table(
            f'{MODEL_NAMES[model]}: CHOSEN CONFIG PER OUTER FOLD',
            ['Fold', 'Chosen config', f'Inner NDCG@{n}', f'Test NDCG@{n}', f'Test Recall@{n}'],
            [[f['fold'], _config_label(model, f['best_config']), f'{f["best_inner_ndcg"]:.4f}',
              f'{f["test_ndcg"]:.4f}', f'{f["test_recall"]:.4f}'] for f in folds],
        )

    rows = []
    for name, folds in [(MODEL_NAMES[m], f) for m, f in results.items()] + list(reference.items()):
        rows.append([name, _fmt([f['test_ndcg'] for f in folds], '.4f'), _fmt([f['test_recall'] for f in folds], '.4f')])
    print_table(
        f'NESTED-CV TEST SCORES (mean ± std over outer folds)',
        ['Method', f'NDCG@{n}', f'Recall@{n}'], rows,
        ('Most Played and Random have no hyperparameters and are shown for reference.',),
    )


def _json_safe(value):
    """Replace inf/nan (not valid JSON) with None, recursively."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _default_jobs():
    slurm = os.environ.get('SLURM_CPUS_PER_TASK')
    return int(slurm) if slurm else (os.cpu_count() or 1)


def parse_args():
    parser = argparse.ArgumentParser(description='Nested k-fold hyperparameter tuning on a random sample of the data.')
    parser.add_argument('--samples', type=int, required=True, help='size of the random sample (see --sample-unit)')
    parser.add_argument('--sample-unit', choices=['plays', 'users'], default='plays',
                        help='sample N play records (default) or N users with all of their plays')
    parser.add_argument('--outer-folds', type=int, default=5, help='outer CV folds (test estimate)')
    parser.add_argument('--inner-folds', type=int, default=3, help='inner CV folds (config selection)')
    parser.add_argument('--models', nargs='+', choices=list(MODEL_GRIDS), default=list(MODEL_GRIDS),
                        help='models to tune (default: all)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--jobs', type=int, default=_default_jobs(),
                        help='worker processes for the CV fits (default: $SLURM_CPUS_PER_TASK, else all cores; '
                             '1 runs serially)')
    parser.add_argument('--out', type=Path, default=RESULTS_DIR, help='directory for the JSON results')
    return parser.parse_args()


def main():
    args = parse_args()
    matrix, user_to_idx, track_to_idx = load_processed()
    print(f'Full matrix: {matrix.shape}, {matrix.nnz} plays')

    sample, sample_users, sample_tracks = sample_data(
        matrix, user_to_idx, track_to_idx, args.samples, unit=args.sample_unit, seed=args.seed,
    )
    print(f'Sample ({args.samples} {args.sample_unit}): {sample.shape[0]} users x {sample.shape[1]} tracks, '
          f'{sample.nnz} plays')
    for model in args.models:
        n_configs = len(expand_grid(model))
        fits = n_configs * args.outer_folds * (args.inner_folds + 1)
        print(f'{MODEL_NAMES[model]}: {n_configs} configs -> {fits} fits')
    print(f'Running fits on {args.jobs} worker process(es)', flush=True)

    t0 = perf_counter()
    results, reference = nested_cv(
        sample, sample_users, sample_tracks, args.models,
        outer_folds=args.outer_folds, inner_folds=args.inner_folds, seed=args.seed, jobs=args.jobs,
    )
    total_sec = perf_counter() - t0
    summarize(results, reference)
    print(f'\nTotal tuning time: {total_sec:.1f}s')

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f'tuning_{args.samples}{args.sample_unit}_{datetime.now():%Y%m%d_%H%M%S}.json'
    record = {
        'args': {**vars(args), 'out': str(args.out)},
        'sample': {'users': sample.shape[0], 'tracks': sample.shape[1], 'plays': int(sample.nnz)},
        'grid': {model: MODEL_GRIDS[model] for model in args.models},
        'results': results,
        'reference': reference,
        'total_sec': total_sec,
    }
    with open(path, 'w') as f:
        json.dump(_json_safe(record), f, indent=2)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
