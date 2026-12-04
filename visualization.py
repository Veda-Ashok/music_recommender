"""
Figures for every part of the pipeline: the data, the splits, training, and the k-fold evaluation.

evaluation.py calls generate_all() at the end of every run. Each figure is saved to figures/:

Data
  dataset_overview.png     plays per user, the popularity long tail, play-count and listener distributions,
                           listening time-of-week, and how much users overlap
  merged_titles.png        titles shared by several artists (why tracks are keyed by (artist, title))
  confidence_weighting.png how play counts become confidence weights c_ui
  evaluation_splits.png    per user, held-out entries that are scored vs dropped as cold-start tracks

Training
  loss_curves.png          loss over epochs/sweeps for the MF models (no SGD-style ALS), raw and as a fraction of its first value
  training_curves.png      loss, validation NDCG@10 and Recall@10 for each MF model, every fold

Evaluation
  model_comparison.png     test NDCG@10 and Recall@10 per method, no SGD-style ALS (bars = mean, dots = folds)
  fold_heatmap.png         test NDCG@10 per method and fold
  metrics_at_k.png         NDCG@k and Recall@k for k = 1..50
  per_user_ndcg.png        test NDCG@10 per method and user
  efficiency.png           refit time vs NDCG@10, and where the best validation step falls in each budget
  popularity_bias.png      how popular each method's recommendations are, and how many distinct tracks it shows
  recommendation_overlap.png  mean Jaccard overlap of top-10 lists between methods

Animations (from visualize.py's factor-space view)
  sgd_training.gif, als_training.gif, and sgd_sampled_training.gif with the sampled loss included
  knn_scores.gif, knn_binary_scores.gif, most_played_scores.gif, random_scores.gif: the same user and tracks placed by each baseline's score
  separation_race.gif      all five methods side by side, ranking training plays vs never-played tracks

The sampled-loss SGD is left out of every figure unless include_sampled is True.
"""
import numpy as np
from datetime import datetime
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter, PercentFormatter
from pathlib import Path
import csv

from utils.evaluation_utils import kfold_splits, split_holdout

DATA_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = DATA_ROOT / 'data' / 'raw' / 'userid-timestamp-artid-artname-traid-traname.tsv'
FIGURES_PATH = DATA_ROOT / 'figures' / '1k'
COLS = ['userid', 'timestamp', 'artid', 'artname', 'traid', 'traname']

SAMPLED_SGD = 'SGD MF (sampled loss)'
SGD_STYLE_ALS = 'ALS (SGD-style objective)'
MF_METHODS = ('SGD MF (paper loss)', 'HKV ALS', SAMPLED_SGD, SGD_STYLE_ALS)

SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
TEXT_MUTED = '#8a8984'
GRID = '#e4e3df'
NEUTRAL = '#c3c2b7'
# reference categorical palette in its fixed slot order; each method keeps its slot in every figure
METHOD_COLORS = {
    'SGD MF (paper loss)': '#2a78d6',
    'HKV ALS': '#eb6834',
    'ALS (SGD-style objective)': '#1baf7a',
    SAMPLED_SGD: '#eda100',
    'Most Played': '#e87ba4',
    'KNN Binary': '#008300',
    'KNN': '#6250d6',
    'Random': '#e34948',
}
SEQUENTIAL = 'Blues'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_SECONDARY, 'axes.titlecolor': TEXT_PRIMARY,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY, 'text.color': TEXT_PRIMARY,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
    'legend.frameon': False,
})


def _subtitle(fig, text):
    fig.suptitle(text, x = 0.01, ha = 'left', fontsize = 9, color = TEXT_SECONDARY, fontweight = 'normal')


def _visible(methods, include_sampled):
    return [m for m in methods if include_sampled or m != SAMPLED_SGD]


# ---------------------------------------------------------------------------------------------------------------------
# Statistics gathered during evaluation
# ---------------------------------------------------------------------------------------------------------------------

def recommendation_stats(scores, train, holdout, max_k = 50):
    """
    Per-user Recall@k and NDCG@k for every k up to max_k, plus each user's top-10 list and how many training
    listeners each recommended and held-out track has. Ranks exactly like ranking_metrics: tracks already in train
    are never recommended, and users with no held-out tracks get NaN.
    """

    n_users = train.shape[0]
    discounts = 1 / np.log2(np.arange(2, max_k + 2))
    ideal_cum = np.cumsum(discounts)
    ks = np.arange(1, max_k + 1)
    recall = np.full((n_users, max_k), np.nan)
    ndcg = np.full((n_users, max_k), np.nan)
    top = np.zeros((n_users, 10), dtype = int)

    for user in range(n_users):
        if callable(scores):
            user_scores = np.asarray(scores(user, user + 1)[0], dtype = float).copy()
        elif np.asarray(scores).ndim == 1:
            user_scores = np.asarray(scores, dtype = float).copy()
        else:
            user_scores = np.asarray(scores[user], dtype = float).copy()
        user_scores[train[user].indices] = -np.inf
        top_k = np.argpartition(-user_scores, max_k)[:max_k]
        top_k = top_k[np.argsort(-user_scores[top_k], kind = 'stable')]
        top[user] = top_k[:10]

        relevant = holdout[user].indices
        if len(relevant) == 0:
            continue
        hits = np.isin(top_k, relevant)
        recall[user] = np.cumsum(hits) / len(relevant)
        ndcg[user] = np.cumsum(hits * discounts) / ideal_cum[np.minimum(ks, len(relevant)) - 1]

    listeners = np.diff(train.tocsc().indptr)
    return {
        'recall': recall, 'ndcg': ndcg, 'top': top,
        'top_listeners': listeners[top], 'test_listeners': listeners[holdout.indices],
    }


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------

def plot_dataset_overview(plays, matrix, user_names):
    """ Six panels describing who listens to what, how much, and when. """

    fig, axes = plt.subplots(2, 3, figsize = (16, 9.5))
    per_user_plays = np.asarray(matrix.sum(axis = 1)).ravel()
    per_user_tracks = np.diff(matrix.indptr)
    order = np.argsort(per_user_plays)
    blue = METHOD_COLORS['SGD MF (paper loss)']

    # (a) plays per user
    ax = axes[0, 0]
    ax.barh(range(len(order)), per_user_plays[order], color = blue, height = 0.7)
    if len(order) <= 40:
        for y, u in enumerate(order):
            ax.text(
                per_user_plays[u],
                y,
                f"  {per_user_plays[u]:,.0f} plays · {per_user_tracks[u]:,} tracks",
                va='center',
                fontsize=8,
                color=TEXT_SECONDARY,
            )
    ax.set_yticks(range(len(order)), [user_names[u] for u in order])
    ax.set_xlim(0, per_user_plays.max() * 1.6)
    ax.grid(axis = 'y', visible = False)
    ax.set_xlabel('Total plays')
    ax.set_title(f'Activity varies {per_user_plays.max() / per_user_plays.min():.0f}x between users', loc = 'left')

    # (b) popularity long tail
    ax = axes[0, 1]
    track_plays = np.sort(np.asarray(matrix.sum(axis = 0)).ravel())[::-1]
    ax.loglog(np.arange(1, len(track_plays) + 1), track_plays, color = blue, linewidth = 2)
    top_share = track_plays[:int(len(track_plays) * 0.01)].sum() / track_plays.sum()
    ax.set_xlabel('Track rank by total plays')
    ax.set_ylabel('Total plays')
    ax.set_title(f'Long tail: the top 1% of tracks get {top_share:.0%} of plays', loc = 'left')

    # (c) plays per (user, track) entry
    ax = axes[0, 2]
    counts = matrix.data
    bins = np.unique(np.logspace(0, np.log10(counts.max() + 1), 30).astype(int))
    ax.hist(counts, bins = bins, color = blue, edgecolor = SURFACE, linewidth = 1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Plays of one track by one user')
    ax.set_ylabel('# of (user, track) entries')
    ax.set_title(f'{(counts == 1).mean():.0%} of entries are a single play', loc = 'left')

    # (d) listeners per track
    ax = axes[1, 0]
    listeners = np.diff(matrix.tocsc().indptr)
    values, freq = np.unique(listeners, return_counts = True)
    ax.bar(values, freq, color = blue, width = 0.7)
    for v, f in zip(values, freq):
        ax.text(v, f, f"{f / freq.sum():.0%}", ha = 'center', va = 'bottom', fontsize = 8, color = TEXT_SECONDARY)
    ax.set_yscale('log')
    ax.set_xticks(values)
    ax.grid(axis = 'x', visible = False)
    ax.set_xlabel('# of users who played the track')
    ax.set_ylabel('# of tracks')
    ax.set_title('Most tracks have one listener (cold for CF)', loc = 'left')

    # (e) time of week
    ax = axes[1, 1]
    # parsed with the standard library: pandas' datetime parsing segfaulted here on Python 3.14 + pandas 3.0
    dt = pd.to_datetime(plays['timestamp'], utc=True, errors='coerce')
    valid = dt.notna()
    days = dt.loc[valid].dt.dayofweek.to_numpy(dtype=int)
    hours = dt.loc[valid].dt.hour.to_numpy(dtype=int)
    grid = np.zeros((7, 24))
    np.add.at(grid, (days, hours), 1)
    image = ax.imshow(grid, aspect = 'auto', cmap = SEQUENTIAL)
    ax.set_yticks(range(7), ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    ax.set_xticks(range(0, 24, 3))
    ax.grid(False)
    ax.set_xlabel('Hour of day (as logged)')
    ax.set_title('When people listen', loc = 'left')
    fig.colorbar(image, ax = ax, label = 'Plays', shrink = 0.85)

    # (f) user overlap
    ax = axes[1, 2]
    binary = (matrix > 0).astype(float)
    shared = (binary @ binary.T).toarray()
    sizes = np.diag(shared)
    jaccard = shared / (sizes[:, None] + sizes[None, :] - shared)
    np.fill_diagonal(jaccard, np.nan)
    image = ax.imshow(jaccard[np.ix_(order, order)], cmap = SEQUENTIAL, vmin = 0)
    names = [user_names[u] for u in order]
    ax.set_xticks(range(len(order)), names, rotation = 60, ha = 'right', fontsize = 8)
    ax.set_yticks(range(len(order)), names, fontsize = 8)
    ax.grid(False)
    ax.set_title('Users share few tracks (Jaccard overlap)', loc = 'left')
    fig.colorbar(image, ax = ax, shrink = 0.85)

    density = matrix.nnz / np.prod(matrix.shape)
    _subtitle(fig, f"{matrix.shape[0]} users × {matrix.shape[1]:,} tracks, {matrix.nnz:,} played entries "
                   f"({density:.2%} dense), {len(plays):,} raw plays")
    fig.tight_layout(rect = (0, 0, 1, 0.97))
    return fig


def plot_merged_titles(plays, n = 15):
    """ Titles shared by the most artists; keying on title alone would merge these into one track. """

    from visualize import plot_merged_titles as merged_titles
    adapted = plays.rename(columns={'traname': 'Track', 'artname': 'Artist'})
    return merged_titles(adapted, n)


def plot_confidence_weighting(matrix, alpha = 1.0, epsilon = 1.0):
    """ The paper's log confidence next to its linear form, over the play counts that actually occur. """

    fig, (curve_ax, cdf_ax) = plt.subplots(1, 2, figsize = (12, 4.2))
    plays = np.arange(0, int(np.percentile(matrix.data, 99.9)) + 1)
    log_conf = 1 + alpha * np.log1p(plays / epsilon)
    linear_conf = 1 + 40 * plays

    curve_ax.plot(plays, log_conf, color = METHOD_COLORS['SGD MF (paper loss)'], linewidth = 2)
    curve_ax.plot(plays, linear_conf, color = METHOD_COLORS['HKV ALS'], linewidth = 2)
    curve_ax.set_yscale('log')
    curve_ax.text(plays[-1], log_conf[-1] * 1.3, f'1 + {alpha:g}·log(1 + r/{epsilon:g})  (used)', ha = 'right',
                  fontsize = 9, color = TEXT_PRIMARY)
    curve_ax.text(plays[-1], linear_conf[-1] * 0.45, '1 + 40 r  (paper\'s linear form)', ha = 'right',
                  fontsize = 9, color = TEXT_PRIMARY)
    curve_ax.set_xlabel('Plays r of a track by a user')
    curve_ax.set_ylabel('Confidence c_ui')
    curve_ax.set_title('Log confidence keeps heavy repeats from dominating', loc = 'left')

    sorted_counts = np.sort(matrix.data)
    cdf_ax.plot(sorted_counts, np.arange(1, len(sorted_counts) + 1) / len(sorted_counts),
                color = METHOD_COLORS['SGD MF (paper loss)'], linewidth = 2)
    cdf_ax.set_xscale('log')
    cdf_ax.yaxis.set_major_formatter(PercentFormatter(1))
    for q in (0.5, 0.9, 0.99):
        value = np.quantile(sorted_counts, q)
        cdf_ax.axhline(q, color = GRID, linewidth = 1)
        cdf_ax.text(value * 1.15, q - 0.045, f'{q:.0%} ≤ {value:.0f} plays', fontsize = 8, color = TEXT_SECONDARY)
    cdf_ax.set_xlabel('Plays per played (user, track) entry')
    cdf_ax.set_ylabel('Share of entries')
    cdf_ax.set_title('Distribution the weights are applied to', loc = 'left')
    fig.tight_layout()
    return fig


def plot_evaluation_splits(matrix, user_names, n_folds = 5, seed = 42):
    """ Per user, the held-out entries scored over all folds vs the ones dropped because no one else trained on them. """

    users = np.arange(matrix.shape[0])
    total = np.diff(matrix.indptr)
    scored = np.zeros(len(users))
    for _train, test in kfold_splits(matrix, n_folds = n_folds, seed = seed):
        scored += np.diff(test.indptr)
    dropped = total - scored
    order = np.argsort(total)

    fig, ax = plt.subplots(figsize = (10, 5))
    ax.barh(users, scored[order], color = METHOD_COLORS['SGD MF (paper loss)'], height = 0.7,
            edgecolor = SURFACE, linewidth = 2, label = 'Scored in a test fold')
    ax.barh(users, dropped[order], left = scored[order], color = NEUTRAL, height = 0.7, edgecolor = SURFACE,
            linewidth = 2, label = 'Dropped: track has no training plays')
    if len(order) <= 40:
        for y, u in enumerate(order):
            ax.text(
                total[u],
                y,
                f'  {dropped[u] / total[u]:.0%} dropped',
                va='center',
                fontsize=8,
                color=TEXT_SECONDARY,
            )
    ax.set_yticks(users, [user_names[u] for u in order])
    ax.set_xlim(0, total.max() * 1.18)
    ax.grid(axis = 'y', visible = False)
    ax.set_xlabel(f'Played tracks, summed over the {n_folds} test folds')
    ax.set_title(f'{dropped.sum() / total.sum():.0%} of held-out entries are cold-start tracks and are not scored',
                 loc = 'left')
    ax.legend(loc = 'lower right', fontsize = 9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------

def _stack(histories, key):
    """ (folds, steps) array of one history field, padded with NaN if a run stopped early. """

    length = max(len(h) for h in histories)
    out = np.full((len(histories), length), np.nan)
    for i, history in enumerate(histories):
        out[i, :len(history)] = [row.get(key, np.nan) for row in history]
    return out


def _step_label(method):
    return 'ALS sweep' if 'ALS' in method else 'Epoch'


def _training_nnz_by_fold(matrix, n_folds=5, seed=42):
    """nnz of the train split used in evaluation.py for each fold (test held out, then 10% val)."""
    nnzs = []
    for fold, (train_val, _test) in enumerate(kfold_splits(matrix, n_folds=n_folds, seed=seed)):
        train, _val = split_holdout(train_val, holdout_frac=0.1, seed=seed + 100 + fold)
        nnzs.append(int(train.nnz))
    return nnzs


# Analytical FLOPs per history step (one SGD epoch / one ALS sweep). Not hardware counters.
# SGD: Y.T@Y and Y@(xx.T) once per user in _run_epoch, plus sparse plays.
# ALS: Y.T@Y and X.T@X once per sweep, observed fxf Grams, f^3 solve per user and item.
flop_estimators = {
    'SGD MF (paper loss)': lambda m, n, nnz, f: 2 * m * n * (f ** 2) + nnz * f,
    'HKV ALS': lambda m, n, nnz, f: (m + n) * (f ** 2) + 2 * nnz * (f ** 2) + (m + n) * (f ** 3),
}


def plot_loss_curves(histories, matrix, include_sampled = False, n_factors = 8, n_folds = 5, seed = 42):
    """
    Compare convergence of the matrix-factorization optimizers.

    Left:
        Raw Hu et al. training loss against each solver's native iteration count.

    Middle:
        Loss relative to the first recorded step against the fraction of each
        solver's training budget used.

    Right:
        The same relative loss against cumulative *estimated FLOPs*, putting SGD
        and ALS on a common computational-work axis as requested. FLOPs are
        estimated from the current implementations, matrix dimensions, fold-wise
        training nnz, and latent dimension. They are not measured hardware counters.
    """

    # SGD-style ALS optimizes a different objective, so it is left out here.
    methods = [m for m in _visible([m for m in MF_METHODS if m in histories], include_sampled)
               if m != SGD_STYLE_ALS]

    fig, (same_ax, rel_ax, flops_ax) = plt.subplots(1, 3, figsize = (19, 4.8))

    finals = {}
    for method in ('SGD MF (paper loss)', 'HKV ALS'):
        if method not in histories:
            continue
        losses = _stack(histories[method], 'loss')
        steps = np.arange(1, losses.shape[1] + 1)
        for fold_losses in losses:
            same_ax.plot(steps, fold_losses, color = METHOD_COLORS[method], linewidth = 1, alpha = 0.35)
        same_ax.plot(steps, np.nanmean(losses, axis = 0), color = METHOD_COLORS[method], linewidth = 2,
                     label = f"{method} ({'sweeps' if 'ALS' in method else 'epochs'})")
        finals[method] = np.array([fold[~np.isnan(fold)][-1] for fold in losses])

    same_ax.set_xscale('log')
    same_ax.set_yscale('log')
    same_ax.set_xlabel('Epoch (SGD) or sweep (ALS), log scale')
    same_ax.set_ylabel('Training loss (Hu et al. objective)')
    title = 'Same objective, two solvers'
    if len(finals) == 2:
        gap = (finals['SGD MF (paper loss)'] / finals['HKV ALS'] - 1).mean()
        title += f': SGD ends {gap:+.1%} vs ALS'
    same_ax.set_title(title, loc = 'left')
    same_ax.legend(fontsize = 9)

    for method in methods:
        losses = _stack(histories[method], 'loss')
        relative = losses / losses[:, :1]
        progress = np.arange(1, losses.shape[1] + 1) / losses.shape[1]
        rel_ax.plot(progress, np.nanmean(relative, axis = 0), color = METHOD_COLORS[method], linewidth = 2,
                    label = method)
        rel_ax.fill_between(progress, np.nanmin(relative, axis = 0), np.nanmax(relative, axis = 0),
                            color = METHOD_COLORS[method], alpha = 0.15, linewidth = 0)

    rel_ax.set_yscale('log')
    rel_ax.xaxis.set_major_formatter(PercentFormatter(1))
    rel_ax.set_xlabel('Share of the training budget used')
    rel_ax.set_ylabel('Loss / first-step loss')
    rel_ax.set_title('Convergence vs allotted budget', loc = 'left')
    rel_ax.legend(fontsize = 9)

    train_nnzs = _training_nnz_by_fold(matrix, n_folds = n_folds, seed = seed)
    n_users, n_items = matrix.shape

    for method in ('SGD MF (paper loss)', 'HKV ALS'):
        if method not in histories:
            continue

        losses = _stack(histories[method], 'loss')
        relative = losses / losses[:, :1]
        fold_x = []

        for fold_idx, fold_losses in enumerate(losses):
            nnz = train_nnzs[min(fold_idx, len(train_nnzs) - 1)]
            flops_per_step = flop_estimators[method](n_users, n_items, nnz, n_factors)
            cumulative = np.arange(1, losses.shape[1] + 1, dtype = float) * flops_per_step
            fold_x.append(cumulative)

            valid = ~np.isnan(fold_losses)
            flops_ax.plot(cumulative[valid] / 1e9,
                          relative[fold_idx, valid],
                          color = METHOD_COLORS[method], linewidth = 1, alpha = 0.20)

        mean_x = np.nanmean(np.vstack(fold_x), axis = 0) / 1e9
        mean_y = np.nanmean(relative, axis = 0)
        flops_ax.plot(mean_x, mean_y, color = METHOD_COLORS[method], linewidth = 2.2, label = method)

    flops_ax.set_xscale('log')
    flops_ax.set_yscale('log')
    flops_ax.set_xlabel('Cumulative estimated FLOPs (billions, log scale)')
    flops_ax.set_ylabel('Loss / first-step loss')
    flops_ax.set_title('Convergence vs computational work', loc = 'left')
    flops_ax.legend(fontsize = 9)

    _subtitle(
        fig,
        f'Training split of each of {len(next(iter(histories.values())))} folds; '
        f'thin lines/bands are folds, bold lines are means. FLOPs are analytical estimates for f={n_factors}, '
        'not hardware counters.'
    )
    fig.tight_layout(rect = (0, 0, 1, 0.95))
    return fig

def plot_training_curves(histories, include_sampled = False):
    """ One row per MF model: training loss, validation NDCG@10 and validation Recall@10 over every fold. """

    methods = _visible([m for m in MF_METHODS if m in histories], include_sampled)
    fig, axes = plt.subplots(len(methods), 3, figsize = (15, 3.4 * len(methods)), squeeze = False)

    for row, method in enumerate(methods):
        color = METHOD_COLORS[method]
        for col, (key, label) in enumerate([('loss', 'training loss'), ('val_ndcg', 'validation NDCG@10'),
                                            ('val_recall', 'validation Recall@10')]):
            ax = axes[row, col]
            values = _stack(histories[method], key)
            steps = np.arange(1, values.shape[1] + 1)
            for fold_values in values:
                ax.plot(steps, fold_values, color = color, linewidth = 1, alpha = 0.3)
            ax.plot(steps, np.nanmean(values, axis = 0), color = color, linewidth = 2)
            if key == 'val_ndcg':
                best = np.nanargmax(values, axis = 1)
                ax.scatter(best + 1, values[np.arange(len(best)), best], s = 40, color = color,
                           edgecolors = SURFACE, linewidths = 2, zorder = 3)
            ax.set_title(f'{method}: {label}', loc = 'left', fontsize = 10)
            ax.set_xlabel(_step_label(method))
            ax.xaxis.set_major_locator(MaxNLocator(integer = True))

    _subtitle(fig, 'Each fold trains on its training split for the full budget, with validation measured every step; '
                   'thin lines are folds, bold lines the mean, dots each fold\'s best validation step')
    fig.tight_layout(rect = (0, 0, 1, 0.98))
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------

def _metric(results, method, key):
    return np.array([row[key] for row in results[method]], dtype = float)


def _ordered_methods(results, include_sampled):
    methods = _visible(list(results), include_sampled)
    return sorted(methods, key = lambda m: _metric(results, m, 'ndcg').mean())


def plot_model_comparison(results, include_sampled = False, k = 10):
    """ Horizontal bars of the mean test metric per method, sorted by NDCG, with each fold as a dot. """

    methods = [m for m in _ordered_methods(results, include_sampled) if m != SGD_STYLE_ALS]
    fig, axes = plt.subplots(1, 2, figsize = (14, 0.55 * len(methods) + 1.8), sharey = True)
    rng = np.random.default_rng(0)
    # recall divides by every held-out track (often thousands), so it needs its own scale
    limits = {key: 1.3 * max(_metric(results, m, key).max() for m in methods) for key in ('ndcg', 'recall')}
    limits['ndcg'] = 1.18

    for ax, (key, label) in zip(axes, [('ndcg', f'NDCG@{k}'), ('recall', f'Recall@{k}')]):
        for y, method in enumerate(methods):
            values = _metric(results, method, key)
            ax.barh(y, values.mean(), height = 0.65, color = METHOD_COLORS[method])
            ax.scatter(values, y + rng.uniform(-0.15, 0.15, len(values)), s = 16, color = TEXT_PRIMARY, zorder = 3)
            ax.text(max(values.max(), values.mean()) + 0.02 * limits[key], y, f'{values.mean():.3f} ± {values.std(ddof = 1):.3f}',
                    va = 'center', fontsize = 8, color = TEXT_PRIMARY)
        ax.set_yticks(range(len(methods)), methods)
        ax.set_xlim(0, limits[key])
        ax.grid(axis = 'y', visible = False)
        ax.set_title(f'Test {label}', loc = 'left')

    n_folds = len(results[methods[0]])
    _subtitle(fig, f'Bars are the mean over {n_folds}-fold cross-validation (± std); dots are individual folds')
    fig.tight_layout(rect = (0, 0, 1, 0.93))
    return fig


def _heatmap(ax, values, row_labels, col_labels, fmt = '{:.2f}', vmin = 0, vmax = 1):
    image = ax.imshow(values, cmap = SEQUENTIAL, vmin = vmin, vmax = vmax, aspect = 'auto')
    for (i, j), value in np.ndenumerate(values):
        if np.isnan(value):
            continue
        dark = (value - vmin) / (vmax - vmin) > 0.55
        ax.text(j, i, fmt.format(value), ha = 'center', va = 'center', fontsize = 8,
                color = SURFACE if dark else TEXT_PRIMARY)
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    return image


def plot_fold_heatmap(results, include_sampled = False):
    """ Test NDCG@10 for every method and fold, to show which folds are hard for everyone. """

    methods = _ordered_methods(results, include_sampled)[::-1]
    values = np.array([_metric(results, m, 'ndcg') for m in methods])
    fig, ax = plt.subplots(figsize = (2 + 1.1 * values.shape[1], 0.5 * len(methods) + 1.5))
    image = _heatmap(ax, values, methods, [f'Fold {i + 1}' for i in range(values.shape[1])])
    fig.colorbar(image, ax = ax, label = 'Test NDCG@10')
    ax.set_title('Test NDCG@10 by fold', loc = 'left')
    fig.tight_layout()
    return fig


def plot_metrics_at_k(rec_stats, include_sampled = False, max_k = 50):
    """ NDCG@k and Recall@k for every k, averaged over users then folds. """

    methods = _visible(list(rec_stats), include_sampled)
    fig, axes = plt.subplots(1, 2, figsize = (14, 5))
    ks = np.arange(1, max_k + 1)

    for ax, key, label in zip(axes, ('ndcg', 'recall'), ('NDCG@k', 'Recall@k')):
        curves = {m: np.mean([np.nanmean(fold[key], axis = 0) for fold in rec_stats[m]], axis = 0) for m in methods}
        for method, curve in sorted(curves.items(), key = lambda item: -item[1][-1]):
            ax.plot(ks, curve, color = METHOD_COLORS[method], linewidth = 2, label = method)
        ax.axvline(10, color = TEXT_MUTED, linewidth = 1, linestyle = '--')
        ax.text(10.5, 0.02, 'k = 10 (reported)', transform = ax.get_xaxis_transform(), fontsize = 8,
                color = TEXT_SECONDARY)
        ax.set_xlabel('k (length of the recommendation list)')
        ax.set_title(f'Test {label}', loc = 'left')
        ax.set_xlim(1, max_k)
    axes[1].legend(fontsize = 8, loc = 'upper left')
    _subtitle(fig, 'Averaged over users, then folds; legend is ordered by the value at k = 50')
    fig.tight_layout(rect = (0, 0, 1, 0.95))
    return fig


def plot_per_user(rec_stats, matrix, user_names, include_sampled = False):
    """ Test NDCG@10 per user and method (mean over folds), users sorted by how many tracks they played. """

    methods = _visible(list(rec_stats), include_sampled)
    methods = sorted(methods, key = lambda m: -np.nanmean([np.nanmean(f['ndcg'][:, 9]) for f in rec_stats[m]]))
    tracks = np.diff(matrix.indptr)
    order = np.argsort(-tracks)
    values = np.array([np.nanmean([fold['ndcg'][:, 9] for fold in rec_stats[m]], axis = 0)[order] for m in methods])

    fig, ax = plt.subplots(figsize = (min(28, 0.25 * len(order) + 4), 0.5 * len(methods) + 2.4))
    image = _heatmap(ax, values, methods, [f'{user_names[u]}\n{tracks[u]:,} tr.' for u in order])
    ax.tick_params(axis = 'x', labelsize = 8)
    fig.colorbar(image, ax = ax, label = 'Test NDCG@10')
    ax.set_title('Who is easy to recommend for? (users sorted by # of tracks played, most first)', loc = 'left')
    fig.tight_layout()
    return fig


def plot_efficiency(results, histories, include_sampled = False):
    """ Left: refit time vs test NDCG@10 per fold. Right: best validation step as a share of each model's budget. """

    methods = _visible([m for m in MF_METHODS if m in results], include_sampled)
    fig, (time_ax, step_ax) = plt.subplots(1, 2, figsize = (13, 4.6))

    for method in methods:
        color = METHOD_COLORS[method]
        runtime, ndcg = _metric(results, method, 'runtime_sec'), _metric(results, method, 'ndcg')
        time_ax.scatter(runtime, ndcg, s = 36, color = color, alpha = 0.55, linewidths = 0)
        time_ax.scatter(runtime.mean(), ndcg.mean(), s = 120, color = color, edgecolors = SURFACE, linewidths = 2,
                        zorder = 3, label = method)
    time_ax.set_xscale('log')
    time_ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f'{x:g}s'))
    time_ax.xaxis.set_minor_formatter(NullFormatter())
    time_ax.set_xlabel('Refit time on train + val (s, log scale)')
    time_ax.set_ylabel('Test NDCG@10')
    time_ax.set_title('Accuracy vs cost (large dots: mean)', loc = 'left')
    time_ax.legend(fontsize = 8)

    for y, method in enumerate(methods):
        budget = max(len(h) for h in histories[method])
        best = _metric(results, method, 'best_epoch')
        step_ax.scatter(best / budget, np.full(len(best), y), s = 60, color = METHOD_COLORS[method],
                        edgecolors = SURFACE, linewidths = 2, zorder = 3)
        step_ax.text(1.06, y, f'budget {budget} · mean best {best.mean():.0f}', va = 'center', fontsize = 8,
                     color = TEXT_SECONDARY)
    step_ax.set_yticks(range(len(methods)), methods)
    step_ax.set_xlim(0, 1.5)
    step_ax.set_xticks(np.linspace(0, 1, 5))
    step_ax.xaxis.set_major_formatter(PercentFormatter(1))
    step_ax.grid(axis = 'y', visible = False)
    step_ax.set_xlabel('Best validation step, as a share of the budget (one dot per fold)')
    step_ax.set_title('Where validation NDCG@10 peaks', loc = 'left')
    fig.tight_layout()
    return fig


def plot_popularity_bias(rec_stats, include_sampled = False):
    """ How many training listeners each method's top-10 tracks have (vs held-out tracks), and catalog coverage. """

    methods = _visible(list(rec_stats), include_sampled)
    mean_listeners = {m: np.mean([fold['top_listeners'].mean() for fold in rec_stats[m]]) for m in methods}
    methods = sorted(methods, key = mean_listeners.get)
    test_listeners = np.mean([fold['test_listeners'].mean() for fold in next(iter(rec_stats.values()))])
    coverage = {m: np.mean([len(np.unique(fold['top'])) for fold in rec_stats[m]]) for m in methods}
    slots = next(iter(rec_stats.values()))[0]['top'].size

    fig, (pop_ax, cov_ax) = plt.subplots(1, 2, figsize = (13, 0.5 * len(methods) + 2), sharey = True)
    for y, method in enumerate(methods):
        pop_ax.barh(y, mean_listeners[method], height = 0.65, color = METHOD_COLORS[method])
        pop_ax.text(mean_listeners[method], y, f' {mean_listeners[method]:.1f}', va = 'center', fontsize = 8)
        cov_ax.barh(y, coverage[method], height = 0.65, color = METHOD_COLORS[method])
        cov_ax.text(coverage[method], y, f' {coverage[method]:.0f}', va = 'center', fontsize = 8)
    pop_ax.axvline(test_listeners, color = TEXT_PRIMARY, linewidth = 1, linestyle = '--')
    pop_ax.text(test_listeners, len(methods) - 0.4, f' held-out tracks: {test_listeners:.1f}', fontsize = 8,
                color = TEXT_PRIMARY)
    pop_ax.set_yticks(range(len(methods)), methods)
    pop_ax.set_xlabel('Mean # of training listeners of a recommended track')
    pop_ax.set_title('Popularity of recommendations', loc = 'left')
    cov_ax.axvline(slots, color = TEXT_MUTED, linewidth = 1, linestyle = '--')
    cov_ax.text(slots, len(methods) - 0.4, f' max {slots}', fontsize = 8, color = TEXT_SECONDARY)
    cov_ax.set_xlabel('Distinct tracks across all users\' top-10 lists')
    cov_ax.set_title('Catalog coverage', loc = 'left')
    for ax in (pop_ax, cov_ax):
        ax.grid(axis = 'y', visible = False)
    _subtitle(fig, 'Mean over folds. A method that matches the dashed line recommends tracks as popular as the ones '
                   'users actually went on to play')
    fig.tight_layout(rect = (0, 0, 1, 0.93))
    return fig


def plot_recommendation_overlap(rec_stats, include_sampled = False):
    """ Mean Jaccard overlap of each pair of methods' top-10 lists, over users and folds. """

    methods = _visible(list(rec_stats), include_sampled)
    n = len(methods)
    overlap = np.zeros((n, n))
    for i, a in enumerate(methods):
        for j, b in enumerate(methods):
            scores = []
            for fold_a, fold_b in zip(rec_stats[a], rec_stats[b]):
                for top_a, top_b in zip(fold_a['top'], fold_b['top']):
                    shared = len(np.intersect1d(top_a, top_b))
                    scores.append(shared / (2 * len(top_a) - shared))
            overlap[i, j] = np.mean(scores)
    np.fill_diagonal(overlap, np.nan)

    fig, ax = plt.subplots(figsize = (0.85 * n + 3.5, 0.7 * n + 1.5))
    image = _heatmap(ax, overlap, methods, methods, vmax = max(0.5, np.nanmax(overlap)))
    ax.set_xticks(range(n), methods, rotation = 35, ha = 'right')
    fig.colorbar(image, ax = ax, label = 'Jaccard overlap of top-10 lists')
    ax.set_title('Do methods recommend the same tracks?', loc = 'left')
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------------------------------------------------

def save_gifs(matrix, include_sampled = False, fps = 6, dpi = 80):
    """ Retrain and animate paper-loss SGD and HKV ALS in factor space (plus sampled-loss SGD if included), then the
    KNN, KNN Binary, Most-played and Random score animations. """

    from matplotlib.animation import PillowWriter
    import visualize
    from sgd_memory_efficient import MatrixFactorizationSGD

    jobs = [
        ('sgd_training.gif', lambda: visualize.animate_sgd_training(*visualize.record_sgd_training(matrix))),
        ('als_training.gif', lambda: visualize.animate_sgd_training(
            *visualize.record_als_training(matrix), method = 'HKV ALS', step_name = 'ALS sweep',
            caption = 'HKV ALS, sweep {step:.0f}: each sweep solves least squares for all users, then all tracks')),
    ]

    if include_sampled:
        def sampled():
            # record_training holds out the same split, so one snapshot per epoch is every train.nnz steps
            train_val, _ = split_holdout(matrix, holdout_frac = 0.2, seed = 0)
            train, _ = split_holdout(train_val, holdout_frac = 0.1, seed = 100)
            snapshots, user, groups, _ = visualize.record_training(
                matrix, lambda seed: MatrixFactorizationSGD(loss = 'sampled', seed = seed),
                epochs_per_frame = train.nnz, progress_every_users = False)
            return visualize.animate_sgd_training(
                snapshots, user, groups, 1, step_name = 'Epoch',
                caption = 'Sampled-loss SGD, epoch {step:.0f}: each step fits one play and 4 sampled unplayed tracks')
        jobs.append(('sgd_sampled_training.gif', sampled))

    for name, build in jobs:
        print(f'Animating {name}')
        animation = build()
        animation.save(FIGURES_PATH / name, writer = PillowWriter(fps = fps), dpi = dpi)
        plt.close(animation._fig)
        print(f'Saved {FIGURES_PATH / name}')

    visualize.save_baseline_gifs(matrix, fps = fps, dpi = dpi)
    visualize.save_separation_race(matrix, fps = fps, dpi = dpi)
    visualize.combine_gifs()


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------

def generate_all(matrix, user_to_idx, results, histories, rec_stats, include_sampled = False, gifs = True,
                 n_folds = 5, seed = 42):
    """ Build and save every figure from one evaluation run. """

    FIGURES_PATH.mkdir(parents = True, exist_ok = True)
    user_names = [name for name, _ in sorted(user_to_idx.items(), key = lambda item: item[1])]

    builders = {
        'confidence_weighting.png': lambda: plot_confidence_weighting(matrix),
        'loss_curves.png': lambda: plot_loss_curves(
            histories, matrix, include_sampled, n_folds=n_folds, seed=seed,
        ),
        'training_curves.png': lambda: plot_training_curves(histories, include_sampled),
        'model_comparison.png': lambda: plot_model_comparison(results, include_sampled),
        'fold_heatmap.png': lambda: plot_fold_heatmap(results, include_sampled),
        'metrics_at_k.png': lambda: plot_metrics_at_k(rec_stats, include_sampled),
        'efficiency.png': lambda: plot_efficiency(results, histories, include_sampled),
        'popularity_bias.png': lambda: plot_popularity_bias(rec_stats, include_sampled),
        'recommendation_overlap.png': lambda: plot_recommendation_overlap(rec_stats, include_sampled),
    }

    # builders = {
    #     'confidence_weighting.png': lambda: plot_confidence_weighting(matrix),
    #     'evaluation_splits.png': lambda: plot_evaluation_splits(matrix, user_names, n_folds, seed),
    #     'loss_curves.png': lambda: plot_loss_curves(histories, include_sampled),
    #     'training_curves.png': lambda: plot_training_curves(histories, include_sampled),
    #     'model_comparison.png': lambda: plot_model_comparison(results, include_sampled),
    #     'fold_heatmap.png': lambda: plot_fold_heatmap(results, include_sampled),
    #     'metrics_at_k.png': lambda: plot_metrics_at_k(rec_stats, include_sampled),
    #     'per_user_ndcg.png': lambda: plot_per_user(rec_stats, matrix, user_names, include_sampled),
    #     'efficiency.png': lambda: plot_efficiency(results, histories, include_sampled),
    #     'popularity_bias.png': lambda: plot_popularity_bias(rec_stats, include_sampled),
    #     'recommendation_overlap.png': lambda: plot_recommendation_overlap(rec_stats, include_sampled),
    # }
    # if RAW_DATA_PATH.exists():
    #     plays = pd.read_csv(RAW_DATA_PATH, sep='\t', names=COLS, header=None, quoting=csv.QUOTE_NONE, dtype=str)
    #     builders['dataset_overview.png'] = lambda: plot_dataset_overview(plays, matrix, user_names)
    #     builders['merged_titles.png'] = lambda: plot_merged_titles(plays)
    # else:
    #     print(f'Skipping raw-data figures: {RAW_DATA_PATH} not found')

    for name, build in builders.items():
        fig = build()
        fig.savefig(FIGURES_PATH / name, dpi = 150, bbox_inches = 'tight')
        plt.close(fig)
        print(f'Saved {FIGURES_PATH / name}')

    if gifs:
        save_gifs(matrix, include_sampled)
