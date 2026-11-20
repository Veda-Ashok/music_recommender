"""Five-fold evaluation for baselines, both SGD losses, and both ALS models.

Merges develop's two SGD variants (paper vs sampled) with the ALS branch's
shared splits, .npz matrix, NDCG checkpointing, and runtime reporting.

Requires develop's ``sgd.py`` (``MatrixFactorizationSGD(loss=...)``).

Every run also saves the figures in visualization.py to figures/ (data, training curves, model comparison, GIFs):

    python3 evaluation.py                    # all figures, sampled-loss SGD left out of them
    python3 evaluation.py --include-sampled  # also plot sampled-loss SGD (and animate it)
    python3 evaluation.py --skip-gifs        # skip the animations, which retrain SGD and ALS
    python3 evaluation.py --no-plots         # metrics only
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from als import MatrixFactorizationALSSGDObjective
from als_paper_loss import MatrixFactorizationALSHKV
from sgd import MatrixFactorizationSGD
from utils.evaluation_utils import get_baseline_scores, kfold_splits, ranking_metrics, split_holdout
from visualization import generate_all, recommendation_stats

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


# A run has converged once its training loss is within this fraction of the loss at the end of the budget.
CONVERGENCE_TOL = 0.01


def convergence_stats(history, tol=CONVERGENCE_TOL):
    """Loss at the first and last step, the % drop, and the first step within tol of the final loss."""
    losses = np.array([row['loss'] for row in history], dtype=float)
    final = losses[-1]
    outside = np.flatnonzero(np.abs(losses - final) > tol * abs(final))
    # the first (1-based) step from which the loss stays within tol for the rest of the run
    converged_step = int(outside[-1]) + 2 if len(outside) else 1
    return {
        'initial_loss': float(losses[0]),
        'final_loss': float(final),
        'loss_drop_pct': float(100 * (losses[0] - final) / losses[0]),
        'converged_step': converged_step,
    }


def _fit_and_score(factory, train, val, train_val, test, k, seed):
    """Select the best validation-NDCG epoch, then refit on all non-test data.

    Besides test Recall/NDCG, the row records runtime and convergence: how long the full-budget selection run took
    (it also scores validation every step), the refit time and seconds per step (refit scores nothing, so it is the
    clean training cost), and convergence_stats() of the selection run's training loss.
    """
    model = factory(seed)
    # Run the full native budget (no early stop) so history contains every step.
    t0 = perf_counter()
    model.fit(train, val=val, k=k, patience=None)
    selection_time = perf_counter() - t0
    best = max(model.history, key=lambda x: x['val_ndcg'])
    best_epoch = best['epoch']

    final_model = factory(seed)
    t0 = perf_counter()
    final_model.fit(train_val, n_epochs=best_epoch, patience=None)
    runtime = perf_counter() - t0

    scores = final_model.predict()
    recall, ndcg = ranking_metrics(scores, train_val, test, k=k)
    return {
        'recall': recall,
        'ndcg': ndcg,
        'best_epoch': best_epoch,
        'best_val_ndcg': best['val_ndcg'],
        'budget': len(model.history),
        'selection_sec': selection_time,
        'runtime_sec': runtime,
        'sec_per_step': runtime / best_epoch,
        **convergence_stats(model.history),
    }, model.history, scores


def k_fold_eval(matrix, user_to_idx, track_to_idx, num_folds=5, k=10, seed=42):
    """Run k-fold cross validation for all algorithms on identical splits.

    Returns (results, histories, rec_stats, baseline_times): per-fold test metrics for every method, every fold's
    training history for each MF model, per-fold per-user ranking stats used by the figures, and the seconds each
    fold took to score all four baselines for every user.
    """
    results = {
        'Most Played': [],
        'Random': [],
        'KNN': [],
        'KNN Binary': [],
    }
    results.update({name: [] for name, _factory in MF_MODELS})
    histories = {name: [] for name, _factory in MF_MODELS}
    rec_stats = {name: [] for name in results}
    baseline_times = []

    for fold, (train_val, test) in enumerate(
        kfold_splits(matrix, n_folds=num_folds, seed=seed)
    ):
        print(f'\nFold {fold + 1}/{num_folds}')
        train, val = split_holdout(
            train_val, holdout_frac=0.1, seed=seed + 100 + fold
        )

        for name, factory in MF_MODELS:
            print(name)
            row, history, scores = _fit_and_score(
                factory, train, val, train_val, test, k, seed + fold
            )
            histories[name].append(history)
            rec_stats[name].append(recommendation_stats(scores, train_val, test))
            results[name].append(row)
            print_fold_row(name, row, k)

        t0 = perf_counter()
        baseline_scores = get_baseline_scores(
            train_val, user_to_idx, track_to_idx, seed=seed + fold
        )
        baseline_times.append(perf_counter() - t0)
        print(f'Baselines: scored all 4 for every user in {baseline_times[-1]:.2f}s')
        for baseline, scores in baseline_scores.items():
            recall, ndcg = ranking_metrics(scores, train_val, test, k=k)
            results[baseline].append({'recall': recall, 'ndcg': ndcg})
            rec_stats[baseline].append(recommendation_stats(scores, train_val, test))
            print(f'{baseline}: NDCG@{k} {ndcg:.4f}, Recall@{k} {recall:.4f}')

    return results, histories, rec_stats, baseline_times


def _mean_std(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return values.mean(), float('nan')
    return values.mean(), values.std(ddof=1)


def print_fold_row(name, row, k=10):
    """One fold's test metrics, runtime and convergence for an MF model."""
    print(
        f'{name}: NDCG@{k} {row["ndcg"]:.4f}, Recall@{k} {row["recall"]:.4f}\n'
        f'  Runtime:     selection run {row["selection_sec"]:.2f}s ({row["budget"]} steps, with val scoring), '
        f'refit {row["runtime_sec"]:.2f}s ({row["best_epoch"]} steps), {1000 * row["sec_per_step"]:.1f} ms/step\n'
        f'  Convergence: loss {row["initial_loss"]:.4g} -> {row["final_loss"]:.4g} '
        f'(-{row["loss_drop_pct"]:.1f}%), within {100 * CONVERGENCE_TOL:g}% of final by step '
        f'{row["converged_step"]}/{row["budget"]}'
        f'{" (still falling at the end of the budget)" if row["converged_step"] == row["budget"] else ""}, best val NDCG@{k} {row["best_val_ndcg"]:.4f} '
        f'at step {row["best_epoch"]}'
    )


def _fmt(values, spec):
    mean, std = _mean_std(values)
    return f'{mean:{spec}} ± {std:{spec}}'


def print_table(title, headers, rows, notes=()):
    """Print rows as a boxed table: text columns left-aligned, numeric columns right-aligned."""
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    numeric = [all(r[i] == '—' or r[i][:1].isdigit() or r[i][:1] in '-.' for r in cells)
               for i in range(len(headers))]
    pad = lambda text, i: text.rjust(widths[i]) if numeric[i] else text.ljust(widths[i])
    line = lambda left, mid, right: left + mid.join('─' * (w + 2) for w in widths) + right

    print(f'\n{title}')
    print(line('┌', '┬', '┐'))
    print('│ ' + ' │ '.join(h.ljust(widths[i]) for i, h in enumerate(headers)) + ' │')
    print(line('├', '┼', '┤'))
    for r in cells:
        print('│ ' + ' │ '.join(pad(c, i) for i, c in enumerate(r)) + ' │')
    print(line('└', '┴', '┘'))
    for note in notes:
        print(f'  {note}')


def _mf_names(results):
    return [name for name, rows in results.items() if rows and 'best_epoch' in rows[0]]


def summarize_efficiency(results, baseline_times, k=10):
    """Runtime and convergence per MF model: one row per fold, then mean ± std over folds."""
    mf = _mf_names(results)
    tol = f'{100 * CONVERGENCE_TOL:g}%'
    notes = (
        f'Converged step: first step after which the training loss stays within {tol} of its value at the end of '
        'the budget; "= budget" means it was still falling.',
        'Selection: the full budget on train, scoring validation every step. Refit: best step count on train + val, '
        'no scoring. ms/step = refit time / refit steps.',
    )

    per_fold = []
    for name in mf:
        for fold, row in enumerate(results[name], start=1):
            per_fold.append([
                name, fold, row['budget'], row['converged_step'], row['best_epoch'],
                f'{row["initial_loss"]:.4g}', f'{row["final_loss"]:.4g}', f'{row["loss_drop_pct"]:.1f}',
                f'{row["selection_sec"]:.2f}', f'{row["runtime_sec"]:.2f}', f'{1000 * row["sec_per_step"]:.1f}',
                f'{row["ndcg"]:.3f}',
            ])
    print_table(
        'RUNTIME AND CONVERGENCE PER FOLD',
        ['Model', 'Fold', 'Budget', f'Converged ({tol})', 'Best val step', 'Start loss', 'End loss', 'Loss drop %',
         'Selection (s)', 'Refit (s)', 'ms/step', f'NDCG@{k}'],
        per_fold, notes,
    )

    aggregate = []
    for name in mf:
        rows = results[name]
        converged = _fmt([r['converged_step'] for r in rows], '.1f')
        if all(r['converged_step'] == r['budget'] for r in rows):
            converged += ' (= budget)'
        aggregate.append([
            name, rows[0]['budget'], converged, _fmt([r['best_epoch'] for r in rows], '.1f'),
            _fmt([r['loss_drop_pct'] for r in rows], '.1f'), _fmt([r['selection_sec'] for r in rows], '.2f'),
            _fmt([r['runtime_sec'] for r in rows], '.2f'), _fmt([1000 * r['sec_per_step'] for r in rows], '.1f'),
            _fmt([r['ndcg'] for r in rows], '.3f'),
        ])
    aggregate.append(['Baselines (all 4, no training)', '—', '—', '—', '—', '—',
                      _fmt(baseline_times, '.2f'), '—', '—'])
    total = sum(r['selection_sec'] + r['runtime_sec'] for name in mf for r in results[name])
    print_table(
        f'RUNTIME AND CONVERGENCE (mean ± std over {len(baseline_times)} folds)',
        ['Model', 'Budget', f'Converged step ({tol})', 'Best val step', 'Loss drop %', 'Selection (s)',
         'Refit (s)', 'ms/step', f'NDCG@{k}'],
        aggregate,
        notes + (f'Baselines row: seconds to score all four baselines for every user, per fold. Total MF training '
                 f'time over all folds: {total:.1f}s; baselines: {sum(baseline_times):.1f}s.',),
    )


def summarize(results, k=10):
    """Test metrics for every method, mean ± std over folds, best first."""
    rows = []
    for alg, alg_rows in sorted(results.items(), key=lambda item: -np.mean([r['ndcg'] for r in item[1]])):
        is_mf = 'best_epoch' in alg_rows[0]
        rows.append([
            alg, _fmt([r['ndcg'] for r in alg_rows], '.4f'), _fmt([r['recall'] for r in alg_rows], '.4f'),
            _fmt([r['best_epoch'] for r in alg_rows], '.1f') if is_mf else '—',
            _fmt([r['runtime_sec'] for r in alg_rows], '.2f') if is_mf else '—',
        ])
    print_table(
        f'{len(next(iter(results.values())))}-FOLD SUMMARY (primary metric: NDCG@{k}, mean ± std, best first)',
        ['Method', f'NDCG@{k}', f'Recall@{k}', 'Best step', 'Refit (s)'],
        rows,
    )


def parse_args():
    parser = argparse.ArgumentParser(description='K-fold evaluation of every recommender, plus figures.')
    parser.add_argument('--folds', type=int, default=5, help='number of cross-validation folds')
    parser.add_argument('--include-sampled', action='store_true',
                        help='include the sampled-loss SGD in the figures and animate it')
    parser.add_argument('--skip-gifs', action='store_true', help='do not regenerate the training animations')
    parser.add_argument('--no-plots', action='store_true', help='only print metrics; save no figures')
    return parser.parse_args()


def main():
    args = parse_args()
    matrix, user_to_idx, track_to_idx = load_processed()
    print(f'Matrix shape: {matrix.shape}; nonzeros: {matrix.nnz}')

    seed = 42
    results, histories, rec_stats, baseline_times = k_fold_eval(
        matrix, user_to_idx, track_to_idx, num_folds=args.folds, k=10, seed=seed
    )
    summarize(results)
    summarize_efficiency(results, baseline_times)

    if not args.no_plots:
        generate_all(
            matrix, user_to_idx, results, histories, rec_stats,
            include_sampled=args.include_sampled, gifs=not args.skip_gifs,
            n_folds=args.folds, seed=seed,
        )


if __name__ == '__main__':
    main()
