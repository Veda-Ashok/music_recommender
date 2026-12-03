"""Hu, Koren & Volinsky (2008) implicit-feedback matrix factorization via ALS.

This file matches the project's ``SGD-paper-loss`` formulation:

    p_ui = 1 if user u played track i, else 0
    c_ui = 1 + alpha * log(1 + r_ui / epsilon)

and minimizes the exact full implicit-feedback objective

    sum_(u,i) c_ui (p_ui - x_u^T y_i)^2
      + reg * (sum_u ||x_u||^2 + sum_i ||y_i||^2).

Unlike SGD, ALS alternates exact regularized least-squares solutions for all user
factors and all track factors. The full dense confidence matrix is never built.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from utils.evaluation_utils import ranking_metrics


DATA_ROOT = Path(__file__).resolve().parent
MATRIX_PATH = DATA_ROOT / "data" / "processed" / "1k" / "user_track_matrix.npz"


def confidence_from_counts(play_counts, alpha=1.0, epsilon=1.0):
    """Paper Eq. (6): c_ui = 1 + alpha * log(1 + r_ui / epsilon)."""
    play_counts = np.asarray(play_counts, dtype=np.float64)
    return 1.0 + alpha * np.log1p(play_counts / epsilon)


class MatrixFactorizationALSHKV:
    """Exact implicit-feedback ALS for the HKV weighted-squared-error objective."""

    def __init__(
        self,
        n_factors=8,
        reg=30.0,
        alpha=1.0,
        epsilon=1.0,
        seed=0,
    ):
        self.n_factors = n_factors
        self.reg = reg
        self.alpha = alpha
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def _update_users(self, train_csr):
        eye = np.eye(self.n_factors)
        yty = self.track_factors.T @ self.track_factors

        for u in range(train_csr.shape[0]):
            start, end = train_csr.indptr[u], train_csr.indptr[u + 1]
            items = train_csr.indices[start:end]
            counts = train_csr.data[start:end]

            A = yty + self.reg * eye
            rhs = np.zeros(self.n_factors)

            if len(items):
                Y_u = self.track_factors[items]
                c = confidence_from_counts(counts, self.alpha, self.epsilon)
                c_minus_1 = c - 1.0

                # Y^T C^u Y = Y^T Y + Y_u^T(C^u-I)Y_u
                A = A + Y_u.T @ (c_minus_1[:, None] * Y_u)
                # Y^T C^u p(u), with p_ui=1 only on observed tracks.
                rhs = Y_u.T @ c

            self.user_factors[u] = np.linalg.solve(A, rhs)

    def _update_items(self, train_csc):
        eye = np.eye(self.n_factors)
        xtx = self.user_factors.T @ self.user_factors

        for i in range(train_csc.shape[1]):
            start, end = train_csc.indptr[i], train_csc.indptr[i + 1]
            users = train_csc.indices[start:end]
            counts = train_csc.data[start:end]

            A = xtx + self.reg * eye
            rhs = np.zeros(self.n_factors)

            if len(users):
                X_i = self.user_factors[users]
                c = confidence_from_counts(counts, self.alpha, self.epsilon)
                c_minus_1 = c - 1.0

                A = A + X_i.T @ (c_minus_1[:, None] * X_i)
                rhs = X_i.T @ c

            self.track_factors[i] = np.linalg.solve(A, rhs)

    def objective(self, train):
        """Compute the exact HKV objective without a dense m-by-n matrix."""
        coo = train.tocoo()
        X, Y = self.user_factors, self.track_factors

        # Loss if every pair were unplayed: sum_ui (x_u^T y_i)^2.
        baseline = np.trace((X.T @ X) @ (Y.T @ Y))

        if coo.nnz:
            scores = np.einsum("ij,ij->i", X[coo.row], Y[coo.col])
            c = confidence_from_counts(coo.data, self.alpha, self.epsilon)
            # Replace baseline s^2 by c(1-s)^2 on observed pairs.
            correction = np.sum(c * (1.0 - scores) ** 2 - scores**2)
        else:
            correction = 0.0

        regularization = self.reg * (np.sum(X**2) + np.sum(Y**2))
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
        """Fit by alternating exact user and item least-squares updates.

        The signature matches ``MatrixFactorizationSGD.fit`` so both models can
        use the same evaluation loop. ``n_epochs`` is the number of ALS sweeps
        (default 15). ``n_iters`` is accepted as an alias.

        ``patience`` is off by default because the current 11-user dataset makes
        validation ranking metrics noisy. If supplied, the best validation-NDCG
        factors are restored when training ends.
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

        self.history = []
        best_ndcg, best_params, stale = -np.inf, None, 0
        t0 = perf_counter()

        for epoch in range(n_sweeps):
            self._update_users(train_csr)
            self._update_items(train_csc)

            loss = self.objective(train_csr)
            elapsed = perf_counter() - t0
            row = {
                "epoch": epoch + 1,
                "iteration": epoch + 1,
                "loss": loss,
                "runtime_sec": elapsed,
            }

            if val is not None:
                recall, ndcg = ranking_metrics(lambda start, end: self.predict(start, end), train_csr, val, k, batch_size = 5)
                row.update({"val_recall": recall, "val_ndcg": ndcg})

                if patience is not None:
                    if ndcg > best_ndcg:
                        best_ndcg, stale = ndcg, 0
                        best_params = (
                            self.user_factors.copy(),
                            self.track_factors.copy(),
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
            self.user_factors, self.track_factors = best_params

        return self

    def predict(self, start, end):
        return self.user_factors[start: end] @ self.track_factors.T


def main():
    from utils.evaluation_utils import split_holdout, popularity_scores

    matrix = load_npz(MATRIX_PATH)
    train_val, test = split_holdout(matrix, holdout_frac=0.2, seed=0)
    train, val = split_holdout(train_val, holdout_frac=0.1, seed=1)
    print(f"Train: {train.nnz}, Val: {val.nnz}, Test: {test.nnz}")

    model = MatrixFactorizationALSHKV().fit(train, val=val)

    # the val plays are known at test time, so don't recommend them either
    k = 10
    recall, ndcg = ranking_metrics(model.predict(), train_val, test, k)
    base_recall, base_ndcg = ranking_metrics(
        popularity_scores(train_val), train_val, test, k
    )
    print(f"Most-played baseline: Recall@{k} {base_recall:.4f}, NDCG@{k} {base_ndcg:.4f}")
    print(f"HKV ALS: Recall@{k} {recall:.4f}, NDCG@{k} {ndcg:.4f}")


if __name__ == "__main__":
    main()
