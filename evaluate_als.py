"""Five-fold evaluation for both ALS implementations using identical splits.

Run from the repository root after putting:
  - als_paper_loss.py
  - als.py
  - this file
in the root, and replacing utils/evaluation_utils.py with the corrected version.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from als_paper_loss import MatrixFactorizationALSHKV
from als import MatrixFactorizationALSSGDObjective
from utils.evaluation_utils import (
    kfold_splits,
    popularity_scores,
    ranking_metrics,
    split_holdout,
)


ROOT = Path(__file__).resolve().parent
MATRIX_PATH = ROOT / "data" / "processed" / "user_track_matrix.npz"


def _best_iteration(history):
    """Pick validation-NDCG best iteration; if tied, take the earliest one."""
    return max(history, key=lambda row: row["val_ndcg"])["iteration"]


def evaluate_model(model_factory, matrix, name, n_folds=5, k=10, seed=42, max_iters=15):
    recalls, ndcgs, runtimes, iterations = [], [], [], []
    baseline_recalls, baseline_ndcgs = [], []

    for fold, (train_val, test) in enumerate(
        kfold_splits(matrix, n_folds=n_folds, seed=seed), start=1
    ):
        print(f"\n{name} — fold {fold}/{n_folds}")

        # Validation is only for choosing how many ALS sweeps to run.
        train, val = split_holdout(
            train_val, holdout_frac=0.1, seed=seed + 100 + fold
        )

        selection_model = model_factory(seed + fold)
        selection_model.fit(
            train,
            n_iters=max_iters,
            val=val,
            k=k,
            patience=None,
            verbose=False,
        )
        best_iter = _best_iteration(selection_model.history)
        iterations.append(best_iter)
        print(f"Best validation iteration: {best_iter}")

        # Refit on all non-test interactions for the selected number of sweeps.
        model = model_factory(seed + fold)
        t0 = perf_counter()
        model.fit(train_val, n_iters=best_iter, val=None, verbose=False)
        runtime = perf_counter() - t0
        runtimes.append(runtime)

        recall, ndcg = ranking_metrics(model.predict(), train_val, test, k)
        recalls.append(recall)
        ndcgs.append(ndcg)

        base_recall, base_ndcg = ranking_metrics(
            popularity_scores(train_val), train_val, test, k
        )
        baseline_recalls.append(base_recall)
        baseline_ndcgs.append(base_ndcg)

        print(
            f"{name}: Recall@{k} {recall:.4f}, NDCG@{k} {ndcg:.4f}, "
            f"refit time {runtime:.2f}s"
        )
        print(
            f"Most-played: Recall@{k} {base_recall:.4f}, "
            f"NDCG@{k} {base_ndcg:.4f}"
        )

    return {
        "recall": np.asarray(recalls),
        "ndcg": np.asarray(ndcgs),
        "runtime": np.asarray(runtimes),
        "best_iter": np.asarray(iterations),
        "baseline_recall": np.asarray(baseline_recalls),
        "baseline_ndcg": np.asarray(baseline_ndcgs),
    }


def summarize(name, result, k=10):
    def ms(x):
        return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"

    print(f"\n{name}")
    print(f"Recall@{k}: {ms(result['recall'])}")
    print(f"NDCG@{k}:  {ms(result['ndcg'])}")
    print(f"Runtime:   {result['runtime'].mean():.2f} ± {result['runtime'].std(ddof=1):.2f} s")
    print(f"Best iter: {result['best_iter'].mean():.1f} ± {result['best_iter'].std(ddof=1):.1f}")


def main():
    matrix = load_npz(MATRIX_PATH)
    print(f"Matrix shape: {matrix.shape}; nonzeros: {matrix.nnz}")

    # Match the hyperparameters in the two corresponding SGD branches.
    hkv = evaluate_model(
        lambda s: MatrixFactorizationALSHKV(
            n_factors=8, reg=30.0, alpha=1.0, epsilon=1.0, seed=s
        ),
        matrix,
        "HKV ALS",
    )

    sgd_style = evaluate_model(
        lambda s: MatrixFactorizationALSSGDObjective(
            n_factors=16, reg=0.01, alpha=1.0, seed=s
        ),
        matrix,
        "ALS (SGD-style objective)",
    )

    print("\n" + "=" * 70)
    print("FIVE-FOLD SUMMARY")
    print("=" * 70)
    summarize("HKV ALS", hkv)
    summarize("ALS (SGD-style objective)", sgd_style)

    # Because the folds are identical, these should match across both evaluations.
    print("\nMost-played baseline")
    print(
        f"Recall@10: {hkv['baseline_recall'].mean():.4f} ± "
        f"{hkv['baseline_recall'].std(ddof=1):.4f}"
    )
    print(
        f"NDCG@10:  {hkv['baseline_ndcg'].mean():.4f} ± "
        f"{hkv['baseline_ndcg'].std(ddof=1):.4f}"
    )


if __name__ == "__main__":
    main()
