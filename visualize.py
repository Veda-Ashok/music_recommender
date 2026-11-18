"""
This module plots the data pipeline and MF recommender results, saving each figure to figures/.

1. merged_titles.png: titles that more than one artist recorded, which were merged into one track before
   tracks were keyed by (artist, title)
2. training_curves.png: training loss and validation NDCG@10 per epoch/sweep for SGD and ALS
3. model_comparison.png: test Recall@10 and NDCG@10 for each method, over k-fold cross-validation
4. sgd_training.gif (with --animate): users and tracks moving in factor space as SGD trains
5. als_training.gif (with --animate-als): the same view for HKV ALS sweeps
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path
from scipy.sparse import load_npz
from als import MatrixFactorizationALSSGDObjective
from als_paper_loss import MatrixFactorizationALSHKV
from sgd import MatrixFactorizationSGD, MATRIX_PATH
from utils.evaluation_utils import split_holdout, kfold_splits, popularity_scores, ranking_metrics

DATA_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = DATA_ROOT / 'data' / 'raw' / 'Lastfm_data.csv'
FIGURES_PATH = DATA_ROOT / 'figures'

SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
METHOD_COLORS = {
    'Random': '#1baf7a',
    'Most-played': '#eb6834',
    'SGD MF': '#2a78d6',
    'HKV ALS': '#6f42c1',
    'ALS (SGD-style)': '#c23b5e',
}
MF_MODELS = (
    ('SGD MF', MatrixFactorizationSGD),
    ('HKV ALS', MatrixFactorizationALSHKV),
    ('ALS (SGD-style)', MatrixFactorizationALSSGDObjective),
)
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_SECONDARY, 'axes.titlecolor': TEXT_PRIMARY,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY, 'text.color': TEXT_PRIMARY,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
})

def plot_merged_titles(plays, n = 15):
    """ Bar chart of the titles shared by the most artists, with before/after track counts in the title. """

    artists_per_title = plays.groupby('Track')['Artist'].nunique()
    shared = artists_per_title[artists_per_title > 1].sort_values().tail(n)
    n_titles = len(artists_per_title)
    n_tracks = len(plays[['Artist', 'Track']].drop_duplicates())

    fig, ax = plt.subplots(figsize = (8, 6))
    ax.barh(shared.index, shared.values, color = METHOD_COLORS['SGD MF'], height = 0.7)
    for y, value in enumerate(shared.values):
        ax.text(value + 0.1, y, str(value), va = 'center', color = TEXT_SECONDARY, fontsize = 9)

    ax.grid(axis = 'y', visible = False)
    ax.set_xlabel('# of distinct artists sharing the title')
    ax.set_title(f"Keying by title alone merged {n_tracks - n_titles:,} tracks\n"
                 f"{n_titles:,} titles vs. {n_tracks:,} (artist, title) tracks; "
                 f"{(artists_per_title > 1).sum():,} titles are shared", loc = 'left')

    return fig


def _plot_method_curves(loss_ax, ndcg_ax, method, history, step_label):
    """One method's loss and validation NDCG, matching the original SGD two-panel layout."""
    epochs = [h['epoch'] for h in history]
    color = METHOD_COLORS[method]
    loss_ax.plot(epochs, [h['loss'] for h in history], color=color, linewidth=1.5)
    ndcg_ax.plot(epochs, [h['val_ndcg'] for h in history], color=color, linewidth=1.5)
    ndcg_ax.axvline(history[-1]['epoch'], color=color, linestyle='--', linewidth=1, alpha=0.7)
    loss_ax.set_title(f'{method}: training loss', loc='left')
    ndcg_ax.set_title(f'{method}: validation NDCG@10', loc='left')
    for ax in (loss_ax, ndcg_ax):
        ax.set_xlabel(step_label)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_training_curves(histories):
    """Loss and validation NDCG for paper-loss SGD and HKV ALS.

    Each method keeps its own x-axis so 300 SGD epochs and 15 ALS sweeps are both readable.
    ALS (SGD-style) uses a different objective and is shown only in the comparison plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    _plot_method_curves(axes[0, 0], axes[0, 1], 'SGD MF', histories['SGD MF'], 'Epoch')
    _plot_method_curves(axes[1, 0], axes[1, 1], 'HKV ALS', histories['HKV ALS'], 'ALS sweep')
    fig.tight_layout()
    return fig


def evaluate_kfold(matrix, n_folds = 5, k = 10, seed = 0):
    """
    Test (Recall@k, NDCG@k) for each method on each of n_folds cross-validation folds, and the first fold's training
    history. Within each fold, 10% of the training entries are held out as validation for the training curves.
    SGD and both ALS models use the same splits and the same fit(train, val) protocol.
    """

    results = {method: [] for method in METHOD_COLORS}
    histories = {}

    for fold, (train_val, test) in enumerate(kfold_splits(matrix, n_folds, seed)):
        train, val = split_holdout(train_val, holdout_frac = 0.1, seed = seed + 100 + fold)
        print(f"Fold {fold + 1}/{n_folds}")

        random_scores = np.random.default_rng(seed + fold).random(matrix.shape)
        results['Random'].append(ranking_metrics(random_scores, train_val, test, k))
        results['Most-played'].append(ranking_metrics(popularity_scores(train_val), train_val, test, k))

        for name, factory in MF_MODELS:
            print(f"  {name}")
            model = factory(seed = seed + fold).fit(train, val = val, k = k)
            histories.setdefault(name, model.history)
            results[name].append(ranking_metrics(model.predict(), train_val, test, k))

    return {method: np.array(scores) for method, scores in results.items()}, histories


def plot_model_comparison(results, k = 10):
    """ Mean of each metric per method as a bar, with each fold as a dot so the spread is visible. """

    fig, axes = plt.subplots(1, 2, figsize = (13, 4), sharey = True)
    methods = list(results)
    rng = np.random.default_rng(0)

    for metric_idx, (ax, name) in enumerate(zip(axes, [f'Recall@{k}', f'NDCG@{k}'])):
        for x, method in enumerate(methods):
            values = results[method][:, metric_idx]
            ax.bar(x, values.mean(), width = 0.6, color = METHOD_COLORS[method])
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values, s = 18, color = TEXT_PRIMARY, zorder = 3)
            ax.text(x, values.max() + 0.04, f"{values.mean():.3f}", ha = 'center', color = TEXT_PRIMARY, fontsize = 9)

        ax.set_xticks(range(len(methods)), methods, rotation = 20, ha = 'right')
        ax.grid(axis = 'x', visible = False)
        ax.set_ylim(0, 1)
        ax.set_title(f'Test {name}', loc = 'left')

    n_folds = len(results[methods[0]])
    fig.suptitle(f"Bars are the mean over {n_folds}-fold cross-validation; dots are individual folds",
                 x = 0.01, ha = 'left', fontsize = 9, color = TEXT_SECONDARY)
    fig.tight_layout()

    return fig


def record_training(matrix, factory, epochs_per_frame = 3, n_other_tracks = 1500, seed = 0,
                    progress_every_users = True):
    """
    Train once, snapshotting factors. Returns the snapshots plus which user and tracks to draw:
    a mid-activity user, a sample of the tracks they played in train, their held-out test tracks, and other tracks.

    SGD snapshots every ``epochs_per_frame`` full user-passes. ALS snapshots every sweep.
    """

    rng = np.random.default_rng(seed)
    train_val, test = split_holdout(matrix, holdout_frac = 0.2, seed = seed)
    train, val = split_holdout(train_val, holdout_frac = 0.1, seed = seed + 100)

    user = int(np.argsort(np.diff(train.indptr))[train.shape[0] // 2])
    played = rng.choice(train[user].indices, min(400, train[user].nnz), replace = False)
    held_out = rng.choice(test[user].indices, min(150, test[user].nnz), replace = False)
    not_played = np.setdiff1d(np.arange(matrix.shape[1]), matrix[user].indices)
    others = rng.choice(not_played, n_other_tracks, replace = False)
    groups = {'Played (train)': played, 'Held out (test)': held_out, 'Not played': others}
    shown = np.concatenate(list(groups.values()))

    snapshots = []
    def snapshot(model, loss):
        snapshots.append({'users': model.user_factors.copy(), 'tracks': model.track_factors[shown].copy(), 'loss': loss})

    model = factory(seed = seed)
    if progress_every_users:
        progress_every = train.shape[0] * epochs_per_frame
    else:
        progress_every = max(1, epochs_per_frame)
    model.fit(train, val = val, on_progress = snapshot, progress_every = progress_every)

    return snapshots, user, groups, epochs_per_frame


def record_sgd_training(matrix, epochs_per_frame = 3, n_other_tracks = 1500, seed = 0):
    return record_training(matrix, MatrixFactorizationSGD, epochs_per_frame, n_other_tracks, seed,
                           progress_every_users = True)


def record_als_training(matrix, epochs_per_frame = 1, n_other_tracks = 1500, seed = 0):
    return record_training(matrix, MatrixFactorizationALSHKV, epochs_per_frame, n_other_tracks, seed,
                           progress_every_users = False)


def animate_sgd_training(snapshots, user, groups, epochs_per_frame, method='SGD MF',
                        step_name='epoch', caption=None):
    """
    Animate factors during training. Predicted preference is x_u^T y_i, so we project onto the
    final direction of x_u (x: how much the factors favor a track for this user) and the main remaining spread (y).
    """

    from matplotlib.animation import FuncAnimation

    final = snapshots[-1]
    x_axis = final['users'][user] / np.linalg.norm(final['users'][user])
    residual = final['tracks'] - np.outer(final['tracks'] @ x_axis, x_axis)
    y_axis = np.linalg.svd(residual - residual.mean(axis = 0), full_matrices = False)[2][0]
    project = lambda factors: np.column_stack([factors @ x_axis, factors @ y_axis])

    track_xy = [project(s['tracks']) for s in snapshots]
    lo, hi = np.percentile(track_xy[-1], 1, axis = 0), np.percentile(track_xy[-1], 99, axis = 0)
    pad = (hi - lo) * 0.08

    # user vectors grow much longer than track vectors; only their direction matters for ranking, so shrink them
    user_scale = 0.9 * hi[0] / np.abs(project(final['users'])).max()
    user_xy = [project(s['users']) * user_scale for s in snapshots]

    bounds = np.cumsum([0] + [len(g) for g in groups.values()])
    styles = [(METHOD_COLORS['Most-played'], 10, 0.8), (METHOD_COLORS['Random'], 14, 0.9), ('#c3c2b7', 6, 0.5)]
    steps = np.arange(1, len(snapshots) + 1) * epochs_per_frame
    losses = [s['loss'] for s in snapshots]

    fig, (space_ax, loss_ax) = plt.subplots(1, 2, figsize = (12, 5.4), gridspec_kw = {'width_ratios': [1.25, 1]})
    space_ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    space_ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    space_ax.set_xlabel('Along the user\'s final factor direction (higher = more recommended)')
    space_ax.set_ylabel('Main remaining direction')
    space_ax.set_title(f"Users and tracks in factor space (users drawn at 1/{1 / user_scale:.0f} scale)", loc = 'left')
    space_ax.axvline(0, color = TEXT_SECONDARY, linewidth = 0.8)

    # draw gray tracks first so the colored groups sit on top
    track_dots = [None] * len(styles)
    for g in reversed(range(len(styles))):
        color, size, alpha = styles[g]
        track_dots[g] = space_ax.scatter([], [], s = size, color = color, alpha = alpha, linewidths = 0, label = list(groups)[g])
    method_color = METHOD_COLORS[method]
    others_dot = space_ax.scatter([], [], s = 30, color = method_color, alpha = 0.4, linewidths = 0, label = 'Other users')
    user_dot = space_ax.scatter([], [], s = 120, color = method_color, edgecolors = SURFACE, linewidths = 2,
                                zorder = 5, label = 'This user')
    handles, labels = space_ax.get_legend_handles_labels()
    order = [labels.index(name) for name in ['This user', 'Other users', *groups]]
    space_ax.legend([handles[i] for i in order], [labels[i] for i in order], loc = 'upper center', fontsize = 8,
                    frameon = False, markerscale = 1.5, ncol = 5, bbox_to_anchor = (0.5, -0.16))

    loss_ax.set_xlim(0, steps[-1])
    loss_ax.set_ylim(0, max(losses) * 1.1)
    loss_ax.set_xlabel(step_name)
    loss_ax.set_title('Full training loss', loc = 'left')
    loss_line, = loss_ax.plot([], [], color = method_color, linewidth = 2)
    loss_dot = loss_ax.scatter([], [], s = 30, color = method_color, zorder = 3)
    title = fig.suptitle('', x = 0.01, ha = 'left', fontweight = 'bold')
    fig.tight_layout(rect = (0, 0, 1, 0.94))

    def draw(frame):
        for g, dots in enumerate(track_dots):
            dots.set_offsets(track_xy[frame][bounds[g]:bounds[g + 1]])
        users = user_xy[frame]
        others_dot.set_offsets(np.delete(users, user, axis = 0))
        user_dot.set_offsets(users[[user]])
        loss_line.set_data(steps[:frame + 1], losses[:frame + 1])
        loss_dot.set_offsets([[steps[frame], losses[frame]]])
        if caption is None:
            title.set_text(
                f"SGD, epoch {steps[frame]:.0f}: each step pulls a user toward its played tracks "
                f"and away from every unplayed one"
            )
        else:
            title.set_text(caption.format(step=steps[frame]))
        return track_dots + [others_dot, user_dot, loss_line, loss_dot, title]

    # hold the last frame so the end state is readable before the GIF loops
    frames = list(range(len(snapshots))) + [len(snapshots) - 1] * 12

    return FuncAnimation(fig, draw, frames = frames, blit = False)


def main():
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[1])
    parser.add_argument('--folds', type = int, default = 5, help = 'number of cross-validation folds')
    parser.add_argument('--animate', action = 'store_true', help = 'only save the SGD training animation')
    parser.add_argument('--animate-als', action = 'store_true', help = 'only save the HKV ALS training animation')
    args = parser.parse_args()

    FIGURES_PATH.mkdir(parents = True, exist_ok = True)

    if args.animate:
        from matplotlib.animation import PillowWriter
        animation = animate_sgd_training(*record_sgd_training(load_npz(MATRIX_PATH)))
        animation.save(FIGURES_PATH / 'sgd_training.gif', writer = PillowWriter(fps = 6), dpi = 80)
        print(f"Saved {FIGURES_PATH / 'sgd_training.gif'}")
        return

    if args.animate_als:
        from matplotlib.animation import PillowWriter
        animation = animate_sgd_training(
            *record_als_training(load_npz(MATRIX_PATH)),
            method='HKV ALS',
            step_name='ALS sweep',
            caption=(
                "HKV ALS, sweep {step:.0f}: each sweep solves least squares "
                "for all users, then all tracks"
            ),
        )
        animation.save(FIGURES_PATH / 'als_training.gif', writer = PillowWriter(fps = 6), dpi = 80)
        print(f"Saved {FIGURES_PATH / 'als_training.gif'}")
        return

    figures = {'merged_titles.png': plot_merged_titles(pd.read_csv(RAW_DATA_PATH))}
    results, history = evaluate_kfold(load_npz(MATRIX_PATH), n_folds = args.folds, seed = 42)
    figures['training_curves.png'] = plot_training_curves(history)
    figures['model_comparison.png'] = plot_model_comparison(results)

    for name, fig in figures.items():
        fig.savefig(FIGURES_PATH / name, dpi = 150, bbox_inches = 'tight')
        print(f"Saved {FIGURES_PATH / name}")

    for method, scores in results.items():
        recall, ndcg = scores.mean(axis = 0)
        print(f"{method}: Recall@10 {recall:.3f}, NDCG@10 {ndcg:.3f}")

if __name__ == '__main__':
    main()
