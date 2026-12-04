"""
This module plots the data pipeline and MF recommender results, saving each figure to figures/.

1. merged_titles.png: titles that more than one artist recorded, which were merged into one track before
   tracks were keyed by (artist, title)
2. training_curves.png: training loss and validation NDCG@10 per epoch/sweep for SGD and ALS
3. model_comparison.png: test Recall@10 and NDCG@10 for each method, over k-fold cross-validation
4. sgd_training.gif (with --animate): users and tracks moving in factor space as SGD trains
5. als_training.gif (with --animate-als): the same view for HKV ALS sweeps
6. knn_scores.gif, knn_binary_scores.gif, most_played_scores.gif, random_scores.gif (with --animate-baselines): the same user and tracks,
   placed by each baseline's score as KNN adds neighbors one at a time, or as Random redraws
7. separation_race.gif (with --animate-race): SGD, ALS, KNN, KNN Binary and Random side by side, each ranking every
   user's training plays against never-played tracks as it trains (no test data)
8. all_methods.gif (with --combine): the SGD, ALS and four baseline GIFs stacked vertically, playing together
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
    'KNN': '#6250d6',
    'KNN Binary': '#008300',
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


# how each group of tracks is drawn: (color, size, alpha)
GROUP_STYLES = {
    'Played (train)': (METHOD_COLORS['Most-played'], 10, 0.8),
    'Held out (test)': (METHOD_COLORS['Random'], 14, 0.9),
    'Not played': ('#c3c2b7', 6, 0.5),
}


def pick_user_and_tracks(matrix, n_other_tracks = 1500, seed = 0, include_held_out = False):
    """
    The split and tracks every animation draws: a mid-activity user, a sample of the tracks they played in train,
    their held-out test tracks (only with include_held_out=True), and tracks they never played.
    Returns (train_val, test, train, val, user, groups).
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
    if not include_held_out:
        del groups['Held out (test)']

    return train_val, test, train, val, user, groups


def record_training(matrix, factory, epochs_per_frame = 3, n_other_tracks = 1500, seed = 0,
                    progress_every_users = True):
    """
    Train once, snapshotting factors. Returns the snapshots plus which user and tracks to draw:
    a mid-activity user, a sample of the tracks they played in train, their held-out test tracks, and other tracks.

    SGD snapshots every ``epochs_per_frame`` full user-passes. ALS snapshots every sweep.
    """

    _train_val, _test, train, val, user, groups = pick_user_and_tracks(matrix, n_other_tracks, seed)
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
    user_scale = 0.9 * hi[0] / np.abs(project(final['users'][[user]])).max()
    user_xy = [project(s['users'][[user]]) * user_scale for s in snapshots]

    bounds = np.cumsum([0] + [len(g) for g in groups.values()])
    styles = [GROUP_STYLES[name] for name in groups]
    steps = np.arange(1, len(snapshots) + 1) * epochs_per_frame
    losses = [s['loss'] for s in snapshots]

    fig, (space_ax, loss_ax) = plt.subplots(1, 2, figsize = (12, 5.4), gridspec_kw = {'width_ratios': [1.25, 1]})
    space_ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    space_ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    space_ax.set_xlabel('Along the user\'s final factor direction (higher = more recommended)')
    space_ax.set_ylabel('Main remaining direction')
    space_ax.set_title(f"This user and tracks in factor space (user drawn at 1/{1 / user_scale:.0f} scale)", loc = 'left')
    space_ax.axvline(0, color = TEXT_SECONDARY, linewidth = 0.8)

    # draw gray tracks first so the colored groups sit on top
    track_dots = [None] * len(styles)
    for g in reversed(range(len(styles))):
        color, size, alpha = styles[g]
        track_dots[g] = space_ax.scatter([], [], s = size, color = color, alpha = alpha, linewidths = 0, label = list(groups)[g])
    method_color = METHOD_COLORS[method]
    user_dot = space_ax.scatter([], [], s = 120, color = method_color, edgecolors = SURFACE, linewidths = 2,
                                zorder = 5, label = 'This user')
    handles, labels = space_ax.get_legend_handles_labels()
    order = [labels.index(name) for name in ['This user', *groups]]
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
        user_dot.set_offsets(user_xy[frame])
        loss_line.set_data(steps[:frame + 1], losses[:frame + 1])
        loss_dot.set_offsets([[steps[frame], losses[frame]]])
        if caption is None:
            title.set_text(
                f"SGD, epoch {steps[frame]:.0f}: each step pulls a user toward its played tracks "
                f"and away from every unplayed one"
            )
        else:
            title.set_text(caption.format(step=steps[frame]))
        return track_dots + [user_dot, loss_line, loss_dot, title]

    # hold the last frame so the end state is readable before the GIF loops
    frames = list(range(len(snapshots))) + [len(snapshots) - 1] * 12

    return FuncAnimation(fig, draw, frames = frames, blit = False)


def separation(scores, played, unplayed):
    """
    How well scores separate played from never-played tracks: the chance a random played track outscores a random
    unplayed one (ties count half). 0.5 is chance, 1 is perfect. Uses only training plays, never test data.
    """

    unplayed_scores = np.sort(scores[unplayed])
    below = np.searchsorted(unplayed_scores, scores[played], side = 'left')
    tied = np.searchsorted(unplayed_scores, scores[played], side = 'right') - below
    return float((below + 0.5 * tied).sum() / (len(played) * len(unplayed)))


def train_only_tracks(matrix, train_val, user):
    """ The user's training plays, and the tracks they never played at all (so test tracks are in neither). """

    played = train_val[user].indices
    unplayed = np.setdiff1d(np.arange(matrix.shape[1]), matrix[user].indices)
    return played, unplayed


BASELINE_CAPTIONS = {
    'KNN': '{method}, {step}: add the next most similar listener\'s plays, weighted by play count',
    'KNN Binary': '{method}, {step}: add the next most similar listener\'s plays, each play counted once',
    'Random': '{method}, {step}: every track gets a fresh random score; nothing is learned',
    'Most-played': '{method}, {step}: add each listener\'s play counts; the same ranking goes to every user',
}


def record_baseline(matrix, method, n_random_draws = 20, seed = 0):
    """
    Score the animated user's tracks with a baseline, one frame per step, on the same split and tracks as
    record_training. Baselines are fit on all non-test data (train + val), as in evaluation.py.

    KNN and KNN Binary add the k = 10 nearest listeners one at a time, most similar first, so the last frame is the
    full KNN score. Most-played adds every user's play counts one user at a time, heaviest listener first, so the
    last frame is total plays per track. Random has nothing to build up, so each frame is a fresh random draw.
    Returns (frames, user, groups, listeners): each frame holds the full score vector, the user's separation between
    training plays and never-played tracks, and a step label; listeners is how many users played each track in
    train + val. No test data is drawn or scored.
    """

    from baselines import compute_user_similarity, find_k_nearest_neighbors

    train_val, _test, _train, _val, user, groups = pick_user_and_tracks(matrix, seed = seed)
    listeners = np.diff(train_val.tocsc().indptr)
    played, unplayed = train_only_tracks(matrix, train_val, user)
    ndcg = lambda scores: separation(scores, played, unplayed)

    frames = []
    if method in ('KNN', 'KNN Binary'):
        votes = train_val.astype(float).tocsr()
        if method == 'KNN Binary':
            votes.data[:] = 1.0
        similarity = compute_user_similarity(votes, user)
        neighbors = find_k_nearest_neighbors(similarity, user, k = 10)[::-1] # most similar first

        scores = np.zeros(matrix.shape[1])
        frames.append({'scores': scores.copy(), 'ndcg': ndcg(scores), 'step': 0, 'label': 'no neighbors yet'})
        for j, neighbor in enumerate(neighbors, start = 1):
            scores += similarity[neighbor] * votes[neighbor].toarray().ravel()
            frames.append({'scores': scores.copy(), 'ndcg': ndcg(scores), 'step': j,
                           'label': f'neighbor {j} of {len(neighbors)} (similarity {similarity[neighbor]:.2f})'})
    elif method == 'Most-played':
        counts = train_val.astype(float).tocsr()
        order = np.argsort(-np.diff(counts.indptr), kind = 'stable') # users with the most distinct tracks first
        scores = np.zeros(matrix.shape[1])
        frames.append({'scores': scores.copy(), 'ndcg': ndcg(scores), 'step': 0, 'label': 'no users yet'})
        for j, other in enumerate(order, start = 1):
            scores += counts[other].toarray().ravel()
            who = 'this user' if other == user else f'user {other}'
            frames.append({'scores': scores.copy(), 'ndcg': ndcg(scores), 'step': j,
                           'label': f'user {j} of {len(order)} ({who}, {int(counts[other].sum()):,} plays)'})
    elif method == 'Random':
        for draw in range(1, n_random_draws + 1):
            scores = np.random.default_rng(seed + draw).random(matrix.shape[1])
            frames.append({'scores': scores, 'ndcg': ndcg(scores), 'step': draw, 'label': f'draw {draw}'})
    else:
        raise ValueError(f'No baseline animation for {method!r}')

    return frames, user, groups, listeners


def animate_baseline(frames, user, groups, listeners, method, seed = 0):
    """
    The baselines' counterpart to animate_sgd_training. They have no factors, so the x-axis is the method's own score
    for this user, as the percent of all tracks it outranks, and the y-axis is how many users played each track.
    The right panel is how well the scores separate this user's training plays from never-played tracks.
    """

    from matplotlib.animation import FuncAnimation

    shown = np.concatenate(list(groups.values()))
    bounds = np.cumsum([0] + [len(g) for g in groups.values()])
    jitter = np.random.default_rng(seed).uniform(-0.35, 0.35, len(shown))
    y = listeners[shown] + jitter

    def percentile(scores):
        ordered = np.sort(scores)
        return 100 * np.searchsorted(ordered, scores[shown], side = 'left') / len(scores)

    track_x = [percentile(f['scores']) for f in frames]
    steps = [f['step'] for f in frames]
    ndcgs = [f['ndcg'] for f in frames]
    color = METHOD_COLORS[method]
    step_name = {'Random': 'Random draw', 'Most-played': 'Users added'}.get(method, 'Neighbors added')

    fig, (space_ax, ndcg_ax) = plt.subplots(1, 2, figsize = (12, 5.4), gridspec_kw = {'width_ratios': [1.25, 1]})
    space_ax.set_xlim(-3, 103)
    space_ax.set_ylim(0.3, listeners.max() + 0.7)
    space_ax.yaxis.set_major_locator(MaxNLocator(integer = True))
    space_ax.set_xlabel('% of all tracks this one outranks for the user (higher = more recommended)')
    space_ax.set_ylabel('Users who played the track in training (jittered)')
    space_ax.set_title(f'{method} scores for one user', loc = 'left')

    styles = [GROUP_STYLES[name] for name in groups]
    track_dots = [None] * len(styles)
    for g in reversed(range(len(styles))): # gray first so the colored groups sit on top
        dot_color, size, alpha = styles[g]
        track_dots[g] = space_ax.scatter([], [], s = size, color = dot_color, alpha = alpha, linewidths = 0,
                                         label = list(groups)[g])
    handles, labels = space_ax.get_legend_handles_labels()
    order = [labels.index(name) for name in groups]
    space_ax.legend([handles[i] for i in order], [labels[i] for i in order], loc = 'upper center', fontsize = 8,
                    frameon = False, markerscale = 1.5, ncol = 3, bbox_to_anchor = (0.5, -0.16))

    ndcg_ax.set_xlim(min(steps) - 0.5, max(steps) + 0.5)
    ndcg_ax.set_ylim(0.4, 1.02)
    ndcg_ax.axhline(0.5, color = TEXT_SECONDARY, linewidth = 0.8, linestyle = ':')
    ndcg_ax.text(ndcg_ax.get_xlim()[1], 0.51, 'chance ', ha = 'right', va = 'bottom', fontsize = 8,
                 color = TEXT_SECONDARY)
    ndcg_ax.xaxis.set_major_locator(MaxNLocator(integer = True))
    ndcg_ax.set_xlabel(step_name)
    ndcg_ax.set_title('Separation: played vs never-played (training only)', loc = 'left')
    ndcg_line, = ndcg_ax.plot([], [], color = color, linewidth = 2)
    ndcg_dot = ndcg_ax.scatter([], [], s = 30, color = color, zorder = 3)
    title = fig.suptitle('', x = 0.01, ha = 'left', fontweight = 'bold')
    fig.tight_layout(rect = (0, 0, 1, 0.94))

    def draw(frame):
        for g, dots in enumerate(track_dots):
            dots.set_offsets(np.column_stack([track_x[frame], y])[bounds[g]:bounds[g + 1]])
        ndcg_line.set_data(steps[:frame + 1], ndcgs[:frame + 1])
        ndcg_dot.set_offsets([[steps[frame], ndcgs[frame]]])
        title.set_text(BASELINE_CAPTIONS[method].format(method = method, step = frames[frame]['label']))
        return track_dots + [ndcg_line, ndcg_dot, title]

    # each KNN frame is a whole neighbor, so show it for a while; hold the last frame before the GIF loops
    repeat = 3 if method != 'Random' else 1
    order = [i for i in range(len(frames)) for _ in range(repeat)] + [len(frames) - 1] * 12

    return FuncAnimation(fig, draw, frames = order, blit = False)


RACE_METHODS = ('SGD MF', 'HKV ALS', 'KNN', 'KNN Binary', 'Random')


def _percentiles(scores):
    """ For each track, the percent of all tracks it outranks (ties share the lowest rank). """

    return 100 * np.searchsorted(np.sort(scores), scores, side = 'left') / len(scores)


def record_separation_race(matrix, n_unplayed = 3000, n_random_draws = 40, seed = 0):
    """
    For every user and method, how the scores rank the user's training plays against tracks they never played, at
    each step: every 3 SGD epochs, every ALS sweep, each KNN neighbor added, each Random draw.

    Every method is fit on train + val only, and the user's test tracks are left out of both groups, so no test data
    is used. Returns {method: [snapshot]}; a snapshot holds the pooled played and never-played percentiles over all
    users (never-played subsampled for plotting), the mean per-user separation, and a step label.
    """

    from baselines import compute_user_similarity, find_k_nearest_neighbors

    rng = np.random.default_rng(seed)
    train_val, _test = split_holdout(matrix, holdout_frac = 0.2, seed = seed)
    m, n = matrix.shape
    tracks = [train_only_tracks(matrix, train_val, user) for user in range(m)]
    shown_unplayed = [rng.choice(unplayed, min(n_unplayed, len(unplayed)), replace = False)
                      for _played, unplayed in tracks]

    def snapshot(score_rows, label):
        played_pct, unplayed_pct, seps = [], [], []
        for user, scores in enumerate(score_rows):
            played, unplayed = tracks[user]
            pct = _percentiles(scores)
            played_pct.append(pct[played])
            unplayed_pct.append(pct[shown_unplayed[user]])
            seps.append(separation(scores, played, unplayed))
        return {'played': np.concatenate(played_pct), 'unplayed': np.concatenate(unplayed_pct),
                'separation': float(np.mean(seps)), 'label': label}

    race = {method: [] for method in RACE_METHODS}

    sgd_epochs, epochs_per_frame = 300, 3
    def on_sgd(model, _loss):
        epoch = model.n_steps // m
        race['SGD MF'].append(snapshot(model.predict(), f'epoch {epoch}/{sgd_epochs}'))
    MatrixFactorizationSGD(seed = seed).fit(train_val, n_epochs = sgd_epochs, patience = None, on_progress = on_sgd,
                                            progress_every = m * epochs_per_frame)

    als_sweeps = 15
    def on_als(model, _loss):
        sweep = len(race['HKV ALS']) + 1
        race['HKV ALS'].append(snapshot(model.predict(), f'sweep {sweep}/{als_sweeps}'))
    MatrixFactorizationALSHKV(seed = seed).fit(train_val, n_epochs = als_sweeps, on_progress = on_als,
                                               progress_every = 1, verbose = False)

    for method in ('KNN', 'KNN Binary'):
        votes = train_val.astype(float).tocsr()
        if method == 'KNN Binary':
            votes.data[:] = 1.0
        neighbor_votes = [] # per user, each neighbor's weighted votes, most similar first
        for user in range(m):
            similarity = compute_user_similarity(votes, user)
            neighbors = find_k_nearest_neighbors(similarity, user, k = 10)[::-1]
            neighbor_votes.append([similarity[j] * votes[j].toarray().ravel() for j in neighbors])
        n_steps = max(len(v) for v in neighbor_votes)
        for step in range(1, n_steps + 1):
            rows = [np.sum(v[:step], axis = 0) if v else np.zeros(n) for v in neighbor_votes]
            race[method].append(snapshot(rows, f'{step}/{n_steps} neighbors'))

    for draw in range(1, n_random_draws + 1):
        rows = np.random.default_rng(seed + draw).random((m, n))
        race['Random'].append(snapshot(rows, f'draw {draw}'))

    return race


def animate_separation_race(race, n_frames = 40):
    """
    One panel per method, all advancing together from the start to the end of their own process. Each panel is a
    histogram of where each user's training plays (orange) and never-played tracks (gray) rank. A method that has
    learned something pushes orange to the right and leaves gray spread out; Random never separates them.
    """

    from matplotlib.animation import FuncAnimation

    bins = np.linspace(0, 100, 26)
    share = lambda values: np.histogram(values, bins = bins)[0] / len(values)
    heights = {method: [(share(s['played']), share(s['unplayed'])) for s in snaps] for method, snaps in race.items()}
    y_max = min(1.0, 1.08 * max(h.max() for pairs in heights.values() for pair in pairs for h in pair))
    progress = np.linspace(0, 1, n_frames)
    pick = lambda method, p: int(round(p * (len(race[method]) - 1)))

    fig, axes = plt.subplots(1, len(race), figsize = (17, 4.8), sharey = True)
    centers, width = (bins[:-1] + bins[1:]) / 2, bins[1] - bins[0]
    bars, labels = {}, {}
    for ax, method in zip(axes, race):
        unplayed = ax.bar(centers, np.zeros(len(centers)), width = width, color = '#c3c2b7', alpha = 0.7,
                          label = 'Never played')
        played = ax.bar(centers, np.zeros(len(centers)), width = width, color = METHOD_COLORS['Most-played'],
                        alpha = 0.75, label = 'Played (training)')
        bars[method] = (played, unplayed)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, y_max)
        ax.grid(axis = 'x', visible = False)
        ax.set_title(method, loc = 'left', color = METHOD_COLORS[method])
        ax.set_xlabel('Rank percentile for the user')
        labels[method] = ax.text(0.03, 0.97, '', transform = ax.transAxes, va = 'top', fontsize = 9,
                                 color = TEXT_PRIMARY)
    axes[0].set_ylabel('Share of tracks')
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _pos: f'{v:.0%}'))
    axes[0].legend(loc = 'upper center', bbox_to_anchor = (0.5, -0.2), ncol = 2, frameon = False, fontsize = 9)
    title = fig.suptitle('', x = 0.01, ha = 'left', fontweight = 'bold')
    fig.tight_layout(rect = (0, 0, 1, 0.92))

    def draw(frame):
        artists = [title]
        for method in race:
            i = pick(method, progress[frame])
            for bar_set, values in zip(bars[method], heights[method][i]):
                for rect, h in zip(bar_set, values):
                    rect.set_height(h)
                artists.extend(bar_set)
            snap = race[method][i]
            labels[method].set_text(f"{snap['label']}\nseparation {snap['separation']:.2f}")
            artists.append(labels[method])
        title.set_text(f'Played vs never-played tracks for all users, training data only: '
                       f'{progress[frame]:.0%} through each method')
        return artists

    frames = list(range(n_frames)) + [n_frames - 1] * 12
    return FuncAnimation(fig, draw, frames = frames, blit = False)


def save_separation_race(matrix, fps = 6, dpi = 80):
    """ Save the five-method separation race to figures/separation_race.gif. """

    from matplotlib.animation import PillowWriter

    animation = animate_separation_race(record_separation_race(matrix))
    animation.save(FIGURES_PATH / 'separation_race.gif', writer = PillowWriter(fps = fps), dpi = dpi)
    plt.close(animation._fig)
    print(f"Saved {FIGURES_PATH / 'separation_race.gif'}")


BASELINE_GIFS = {'KNN': 'knn_scores.gif', 'KNN Binary': 'knn_binary_scores.gif', 'Most-played': 'most_played_scores.gif',
                 'Random': 'random_scores.gif'}


def save_baseline_gifs(matrix, fps = 6, dpi = 80):
    """ Save the KNN, KNN Binary, Most-played and Random score animations to figures/. """

    from matplotlib.animation import PillowWriter

    for method, name in BASELINE_GIFS.items():
        animation = animate_baseline(*record_baseline(matrix, method), method)
        animation.save(FIGURES_PATH / name, writer = PillowWriter(fps = fps), dpi = dpi)
        plt.close(animation._fig)
        print(f'Saved {FIGURES_PATH / name}')


COMBINED_GIFS = ('sgd_training.gif', 'als_training.gif', 'knn_scores.gif', 'knn_binary_scores.gif',
                 'most_played_scores.gif', 'random_scores.gif')


def combine_gifs(names = COMBINED_GIFS, out_name = 'all_methods.gif', tick_ms = 160):
    """
    Stack already-saved GIFs vertically into one, playing together on a shared clock. Shorter GIFs hold their last
    frame until the longest one finishes. Reads the GIFs from figures/, so save them first.
    """

    from PIL import Image

    timelines = []
    for name in names:
        gif = Image.open(FIGURES_PATH / name)
        frames = []
        for i in range(gif.n_frames):
            gif.seek(i)
            # Pillow merges repeated frames into one longer frame, so expand each back into ticks
            ticks = max(1, round(gif.info.get('duration', tick_ms) / tick_ms))
            frames += [gif.convert('RGB')] * ticks
        timelines.append(frames)

    width = max(t[0].width for t in timelines)
    height = sum(t[0].height for t in timelines)
    combined = []
    for tick in range(max(len(t) for t in timelines)):
        canvas = Image.new('RGB', (width, height), 'white')
        top = 0
        for frames in timelines:
            frame = frames[min(tick, len(frames) - 1)]
            canvas.paste(frame, ((width - frame.width) // 2, top))
            top += frame.height
        combined.append(canvas.quantize(colors = 128, method = Image.Quantize.MEDIANCUT))

    combined[0].save(FIGURES_PATH / out_name, save_all = True, append_images = combined[1:], duration = tick_ms,
                     loop = 0, optimize = True)
    print(f'Saved {FIGURES_PATH / out_name}')


def main():
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[1])
    parser.add_argument('--folds', type = int, default = 5, help = 'number of cross-validation folds')
    parser.add_argument('--animate', action = 'store_true', help = 'only save the SGD training animation')
    parser.add_argument('--animate-als', action = 'store_true', help = 'only save the HKV ALS training animation')
    parser.add_argument('--animate-race', action = 'store_true', help = 'only save the five-method separation race')
    parser.add_argument('--animate-baselines', action = 'store_true',
                        help = 'only save the KNN, KNN Binary, Most-played and Random score animations')
    parser.add_argument('--combine', action = 'store_true',
                        help = 'stack the saved SGD, ALS and baseline GIFs vertically into all_methods.gif')
    args = parser.parse_args()

    FIGURES_PATH.mkdir(parents = True, exist_ok = True)

    if args.animate_race:
        save_separation_race(load_npz(MATRIX_PATH))
        return

    if args.combine:
        combine_gifs()
        return

    if args.animate_baselines:
        save_baseline_gifs(load_npz(MATRIX_PATH))
        return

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
