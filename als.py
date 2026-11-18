"""ALS for the full weighted objective corresponding to the project's SGD model.

The project's ordinary SGD model uses

    p_ui = 1 for played tracks, 0 otherwise
    c_ui = 1 + alpha * log(1 + plays_ui) for played tracks, 1 otherwise
    prediction = b_i + x_u^T y_i

and stochastic negative sampling. Standard ALS cannot reproduce a changing random
negative sample exactly, so this file optimizes the *full* weighted objective that
SGD is approximating:

    sum_(u,i) c_ui (p_ui - b_i - x_u^T y_i)^2
      + reg * (||X||_F^2 + ||Y||_F^2 + ||b||_2^2).

Thus the model, confidence rule, and regularization match the SGD formulation; the
optimization procedure differs (full ALS versus sampled stochastic updates).
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from utils.evaluation_utils import ranking_metrics


DATA_ROOT = Path(__file__).resolve().parent
MATRIX_PATH = DATA_ROOT / "data" / "processed" / "user_track_matrix.npz"


def confidence_from_counts(play_counts, alpha=1.0):
    """Match ordinary sgd.py: c_ui = 1 + alpha * log(1 + plays_ui)."""
    return 1.0 + alpha * np.log1p(np.asarray(play_counts, dtype=np.float64))


class MatrixFactorizationALSSGDObjective:
    """ALS for the full implicit weighted objective corresponding to sgd.py."""

    def __init__(self, n_factors=16, reg=0.01, alpha=1.0, seed=0):
        self.n_factors = n_factors
        self.reg = reg
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def _update_users(self, train_csr):
        eye = np.eye(self.n_factors)
        Y = self.track_factors
        b = self.track_bias
        yty = Y.T @ Y
        yt_b = Y.T @ b

        for u in range(train_csr.shape[0]):
            start, end = train_csr.indptr[u], train_csr.indptr[u + 1]
            items = train_csr.indices[start:end]
            counts = train_csr.data[start:end]

            A = yty + self.reg * eye
            # Baseline contribution from all pairs treated as p=0,c=1.
            rhs = -yt_b.copy()

            if len(items):
                Y_u = Y[items]
                b_u = b[items]
                c = confidence_from_counts(counts, self.alpha)
                d = c - 1.0

                A = A + Y_u.T @ (d[:, None] * Y_u)
                # observed actual c*(1-b) minus baseline (-b)
                rhs = rhs + Y_u.T @ (c - d * b_u)

            self.user_factors[u] = np.linalg.solve(A, rhs)

    def _update_items(self, train_csc):
        eye = np.eye(self.n_factors)
        X = self.user_factors
        xtx = X.T @ X
        sum_x = X.sum(axis=0)

        for i in range(train_csc.shape[1]):
            start, end = train_csc.indptr[i], train_csc.indptr[i + 1]
            users = train_csc.indices[start:end]
            counts = train_csc.data[start:end]
            b_i = self.track_bias[i]

            A = xtx + self.reg * eye
            rhs = -b_i * sum_x.copy()

            if len(users):
                X_i = X[users]
                c = confidence_from_counts(counts, self.alpha)
                d = c - 1.0

                A = A + X_i.T @ (d[:, None] * X_i)
                rhs = rhs + X_i.T @ (c - d * b_i)

            self.track_factors[i] = np.linalg.solve(A, rhs)

    def _update_biases(self, train_csc):
        X, Y = self.user_factors, self.track_factors
        m = X.shape[0]
        sum_x = X.sum(axis=0)

        for i in range(train_csc.shape[1]):
            start, end = train_csc.indptr[i], train_csc.indptr[i + 1]
            users = train_csc.indices[start:end]
            counts = train_csc.data[start:end]
            y_i = Y[i]

            # b_i = sum_u c_ui(p_ui - x_u^T y_i) / (sum_u c_ui + reg)
            numerator = -(sum_x @ y_i)
            denominator = m + self.reg

            if len(users):
                X_i = X[users]
                scores = X_i @ y_i
                c = confidence_from_counts(counts, self.alpha)
                d = c - 1.0
                numerator += np.sum(c - d * scores)
                denominator += np.sum(d)

            self.track_bias[i] = numerator / denominator

    def objective(self, train):
        """Exact full weighted objective, computed without dense confidence matrix."""
        coo = train.tocoo()
        X, Y, b = self.user_factors, self.track_factors, self.track_bias
        m = X.shape[0]

        xtx = X.T @ X
        yty = Y.T @ Y
        sum_x = X.sum(axis=0)

        # Baseline sum over all p=0,c=1 pairs of (b_i + x_u^T y_i)^2.
        baseline = (
            np.trace(xtx @ yty)
            + 2.0 * np.dot(b, Y @ sum_x)
            + m * np.dot(b, b)
        )

        if coo.nnz:
            scores = b[coo.col] + np.einsum(
                "ij,ij->i", X[coo.row], Y[coo.col]
            )
            c = confidence_from_counts(coo.data, self.alpha)
            correction = np.sum(c * (1.0 - scores) ** 2 - scores**2)
        else:
            correction = 0.0

        regularization = self.reg * (
            np.sum(X**2) + np.sum(Y**2) + np.sum(b**2)
        )
        return float(baseline + correction + regularization)

    def fit(
        self,
        train,
        n_epochs=15,
        val=None,
        k=10,
        patience=None,
        on_progress=None,
        progress_every=1,
        n_iters=None,
        verbose=True,
    ):
        """Fit by alternating user, item, and bias least-squares updates.

        The signature matches ``MatrixFactorizationSGD.fit`` so both models can
        use the same evaluation loop. ``n_epochs`` is the number of ALS sweeps
        (default 15). ``n_iters`` is accepted as an alias.
        """
        n_sweeps = n_epochs if n_iters is None else n_iters
        train_csr = train.tocsr().astype(np.float64)
        train_csr.sort_indices()
        train_csc = train_csr.tocsc()
        train_csc.sort_indices()

        m, n = train_csr.shape
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = self.rng.normal(0, scale, (m, self.n_factors))
        self.track_factors = self.rng.normal(0, scale, (n, self.n_factors))
        self.track_bias = np.zeros(n)

        self.history = []
        best_ndcg, best_params, stale = -np.inf, None, 0
        t0 = perf_counter()

        for epoch in range(n_sweeps):
            self._update_users(train_csr)
            self._update_items(train_csc)
            self._update_biases(train_csc)

            loss = self.objective(train_csr)
            elapsed = perf_counter() - t0
            row = {
                "epoch": epoch + 1,
                "iteration": epoch + 1,
                "loss": loss,
                "runtime_sec": elapsed,
            }

            if val is not None:
                recall, ndcg = ranking_metrics(self.predict(), train_csr, val, k)
                row.update({"val_recall": recall, "val_ndcg": ndcg})

                if patience is not None:
                    if ndcg > best_ndcg:
                        best_ndcg, stale = ndcg, 0
                        best_params = (
                            self.user_factors.copy(),
                            self.track_factors.copy(),
                            self.track_bias.copy(),
                        )
                    else:
                        stale += 1

                if verbose and (epoch + 1) % 10 == 0:
                    print(
                        f"Epoch {epoch + 1}: loss {loss:.1f}, "
                        f"val Recall@{k} {recall:.4f}, val NDCG@{k} {ndcg:.4f}"
                    )
            elif verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}: loss {loss:.1f}")

            self.history.append(row)

            if on_progress is not None and (epoch + 1) % progress_every == 0:
                on_progress(self, loss)

            if patience is not None and stale >= patience:
                break

        if best_params is not None:
            self.user_factors, self.track_factors, self.track_bias = best_params

        return self

    def predict(self):
        return self.user_factors @ self.track_factors.T + self.track_bias


def main():
    from utils.evaluation_utils import split_holdout, popularity_scores

    matrix = load_npz(MATRIX_PATH)
    train_val, test = split_holdout(matrix, holdout_frac=0.2, seed=0)
    train, val = split_holdout(train_val, holdout_frac=0.1, seed=1)
    print(f"Train: {train.nnz}, Val: {val.nnz}, Test: {test.nnz}")

    model = MatrixFactorizationALSSGDObjective().fit(train, val=val)

    # the val plays are known at test time, so don't recommend them either
    k = 10
    recall, ndcg = ranking_metrics(model.predict(), train_val, test, k)
    base_recall, base_ndcg = ranking_metrics(
        popularity_scores(train_val), train_val, test, k
    )
    print(f"Most-played baseline: Recall@{k} {base_recall:.4f}, NDCG@{k} {base_ndcg:.4f}")
    print(f"ALS (SGD-style objective): Recall@{k} {recall:.4f}, NDCG@{k} {ndcg:.4f}")


if __name__ == "__main__":
    main()
