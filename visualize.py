"""
This module plots the data pipeline and the SGD recommender's results, saving each figure to figures/.

1. merged_titles.png: titles that more than one artist recorded, which were merged into one track before
   tracks were keyed by (artist, title)
2. training_curves.png: SGD training loss and validation NDCG@10 per epoch
3. model_comparison.png: test Recall@10 and NDCG@10 for each method, over several random splits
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
from sgd import MatrixFactorizationSGD, MATRIX_PATH
from utils.evaluation_utils import split_holdout, popularity_scores, ranking_metrics

DATA_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = DATA_ROOT / 'data' / 'raw' / 'Lastfm_data.csv'
FIGURES_PATH = DATA_ROOT / 'figures'

SURFACE = '#fcfcfb'
TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'
METHOD_COLORS = {'Random': '#1baf7a', 'Most-played': '#eb6834', 'SGD MF': '#2a78d6'}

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


def plot_training_curves(history):
    """ Loss and validation NDCG side by side, since they have different scales. """

    epochs = [h['epoch'] for h in history]
    best = max(history, key = lambda h: h['val_ndcg'])

    fig, (loss_ax, ndcg_ax) = plt.subplots(1, 2, figsize = (10, 4))
    loss_ax.plot(epochs, [h['loss'] for h in history], color = METHOD_COLORS['SGD MF'], linewidth = 2, marker = 'o', markersize = 4)
    loss_ax.set_title('Training loss (sampled weighted squared error)', loc = 'left')
    loss_ax.set_xlabel('Epoch')

    ndcg_ax.plot(epochs, [h['val_ndcg'] for h in history], color = METHOD_COLORS['SGD MF'], linewidth = 2, marker = 'o', markersize = 4)
    ndcg_ax.axvline(best['epoch'], color = TEXT_SECONDARY, linestyle = '--', linewidth = 1)
    ndcg_ax.annotate(f"kept epoch {best['epoch']}", (best['epoch'], best['val_ndcg']), xytext = (6, 6),
                     textcoords = 'offset points', color = TEXT_SECONDARY, fontsize = 9)
    ndcg_ax.set_title('Validation NDCG@10', loc = 'left')
    ndcg_ax.set_xlabel('Epoch')

    for ax in (loss_ax, ndcg_ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer = True))
    fig.tight_layout()

    return fig


def evaluate_over_seeds(matrix, n_seeds = 5, k = 10):
    """ Test (Recall@k, NDCG@k) for each method on n_seeds random splits, and the first split's training history. """

    results = {method: [] for method in METHOD_COLORS}
    first_history = None

    for seed in range(n_seeds):
        train_val, test = split_holdout(matrix, holdout_frac = 0.2, seed = seed)
        train, val = split_holdout(train_val, holdout_frac = 0.1, seed = seed + 100)
        print(f"Split {seed + 1}/{n_seeds}")
        model = MatrixFactorizationSGD(seed = seed).fit(train, val = val, k = k)
        first_history = first_history or model.history

        random_scores = np.random.default_rng(seed).random(matrix.shape)
        results['Random'].append(ranking_metrics(random_scores, train_val, test, k))
        results['Most-played'].append(ranking_metrics(popularity_scores(train_val), train_val, test, k))
        results['SGD MF'].append(ranking_metrics(model.predict(), train_val, test, k))

    return {method: np.array(scores) for method, scores in results.items()}, first_history


def plot_model_comparison(results, k = 10):
    """ Mean of each metric per method as a bar, with each split as a dot so the spread is visible. """

    fig, axes = plt.subplots(1, 2, figsize = (10, 4), sharey = True)
    methods = list(results)
    rng = np.random.default_rng(0)

    for metric_idx, (ax, name) in enumerate(zip(axes, [f'Recall@{k}', f'NDCG@{k}'])):
        for x, method in enumerate(methods):
            values = results[method][:, metric_idx]
            ax.bar(x, values.mean(), width = 0.6, color = METHOD_COLORS[method])
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(values)), values, s = 18, color = TEXT_PRIMARY, zorder = 3)
            ax.text(x, values.max() + 0.04, f"{values.mean():.3f}", ha = 'center', color = TEXT_PRIMARY, fontsize = 9)

        ax.set_xticks(range(len(methods)), methods)
        ax.grid(axis = 'x', visible = False)
        ax.set_ylim(0, 1)
        ax.set_title(f'Test {name}', loc = 'left')

    n_splits = len(results[methods[0]])
    fig.suptitle(f"Bars are the mean over {n_splits} random splits; dots are individual splits",
                 x = 0.01, ha = 'left', fontsize = 9, color = TEXT_SECONDARY)
    fig.tight_layout()

    return fig


def main():
    parser = argparse.ArgumentParser(description = __doc__.split('\n')[1])
    parser.add_argument('--seeds', type = int, default = 5, help = 'number of random splits to evaluate')
    args = parser.parse_args()

    FIGURES_PATH.mkdir(parents = True, exist_ok = True)

    figures = {'merged_titles.png': plot_merged_titles(pd.read_csv(RAW_DATA_PATH))}
    results, history = evaluate_over_seeds(load_npz(MATRIX_PATH), n_seeds = args.seeds)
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
