"""
This module trains the matrix factorization recommender with stochastic gradient descent.

Play counts are implicit feedback: a play shows interest, but a missing entry doesn't show dislike. Following
Hu, Koren & Volinsky (2008), we therefore fit a binary preference r_ui, weighted by a confidence that grows with
play count. For user u and track i the model predicts r_ui = b_i + p_u^T q_i, and we minimize

    sum_(u, i) c_ui (r_ui - b_i - p_u^T q_i)^2 + reg (||p_u||^2 + ||q_i||^2 + b_i^2)

where observed entries have r_ui = 1 and c_ui = 1 + alpha log(1 + plays). Summing over every unobserved entry is
too expensive for SGD, so each epoch samples negatives_per_positive unobserved tracks (r_ui = 0, c_ui = 1) per play.
"""
import numpy as np
from pathlib import Path
from scipy.sparse import load_npz
from utils.evaluation_utils import split_holdout, popularity_scores, ranking_metrics

DATA_ROOT = Path(__file__).resolve().parent
MATRIX_PATH = DATA_ROOT / 'data' / 'processed' / 'user_track_matrix.npz'

def confidence_from_counts(play_counts, alpha = 1.0):
    """ Map raw play counts to confidence weights. """

    return 1 + alpha * np.log1p(play_counts)


class MatrixFactorizationSGD:
    """ Weighted implicit-feedback matrix factorization, fit one entry at a time. """

    def __init__(self, n_factors = 16, learning_rate = 0.02, lr_decay = 0.95, reg = 0.01, alpha = 1.0,
                 negatives_per_positive = 4, seed = 0):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.lr_decay = lr_decay
        self.reg = reg
        self.alpha = alpha
        self.negatives_per_positive = negatives_per_positive
        self.rng = np.random.default_rng(seed)

    def _step(self, user, track, target, confidence, lr):
        """ Take one gradient step on a single entry and return its weighted squared error. """

        p = self.user_factors[user]
        q = self.track_factors[track]
        error = target - self.track_bias[track] - p @ q

        # dropping the factor of 2 from the gradient, which just rescales the learning rate
        step = lr * confidence * error
        p_update = step * q - lr * self.reg * p
        q_update = step * p - lr * self.reg * q
        self.user_factors[user] += p_update
        self.track_factors[track] += q_update
        self.track_bias[track] += step - lr * self.reg * self.track_bias[track]

        return confidence * error ** 2

    def _run_epoch(self, rows, cols, confidences, seen, lr, on_progress = None, progress_every = 1000):
        """ Visit every observed entry once in random order, with sampled negatives after each. """

        n_tracks = self.track_factors.shape[0]
        n_negatives = self.negatives_per_positive
        negatives = self.rng.integers(n_tracks, size = (len(rows), n_negatives))
        total_loss, chunk_start = 0.0, 0.0

        for step, idx in enumerate(self.rng.permutation(len(rows)), start = 1):
            user = rows[idx]
            total_loss += self._step(user, cols[idx], 1.0, confidences[idx], lr)

            for track in negatives[idx]:
                while track in seen[user]: # resample so a played track is never treated as a negative
                    track = self.rng.integers(n_tracks)
                total_loss += self._step(user, track, 0.0, 1.0, lr)

            if on_progress is not None and step % progress_every == 0:
                on_progress(self, (total_loss - chunk_start) / (progress_every * (1 + n_negatives)))
                chunk_start = total_loss

        return total_loss / (len(rows) * (1 + n_negatives))

    def fit(self, train, n_epochs = 30, val = None, k = 10, patience = 5, on_progress = None, progress_every = 1000):
        """
        Train on a sparse user-track matrix, stopping early if a val matrix is given and NDCG@k stops improving.
        If given, on_progress(model, mean loss) is called every progress_every observed entries, e.g. to animate training.
        """

        m, n = train.shape
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = self.rng.normal(0, scale, (m, self.n_factors))
        self.track_factors = self.rng.normal(0, scale, (n, self.n_factors))
        self.track_bias = np.zeros(n)

        coo = train.tocoo()
        rows, cols = coo.row, coo.col
        confidences = confidence_from_counts(coo.data, self.alpha)
        seen = [set(train[user].indices.tolist()) for user in range(m)]

        best_ndcg, best_params, stale_epochs = -np.inf, None, 0
        lr = self.learning_rate
        self.history = [] # per-epoch loss and val metrics, for plotting

        for epoch in range(n_epochs):
            loss = self._run_epoch(rows, cols, confidences, seen, lr, on_progress, progress_every)
            lr *= self.lr_decay

            if val is None:
                self.history.append({'epoch': epoch + 1, 'loss': loss})
                print(f"Epoch {epoch + 1}: loss {loss:.4f}")
                continue

            recall, ndcg = ranking_metrics(self.predict(), train, val, k)
            self.history.append({'epoch': epoch + 1, 'loss': loss, 'val_recall': recall, 'val_ndcg': ndcg})
            print(f"Epoch {epoch + 1}: loss {loss:.4f}, val Recall@{k} {recall:.4f}, val NDCG@{k} {ndcg:.4f}")

            if ndcg > best_ndcg:
                best_ndcg, stale_epochs = ndcg, 0
                best_params = (self.user_factors.copy(), self.track_factors.copy(), self.track_bias.copy())
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        if best_params is not None:
            self.user_factors, self.track_factors, self.track_bias = best_params

        return self

    def predict(self):
        """ Return the m by n matrix of predicted preferences. """

        return self.user_factors @ self.track_factors.T + self.track_bias


def main():
    matrix = load_npz(MATRIX_PATH)
    train_val, test = split_holdout(matrix, holdout_frac = 0.2, seed = 0)
    train, val = split_holdout(train_val, holdout_frac = 0.1, seed = 1)
    print(f"Train: {train.nnz}, Val: {val.nnz}, Test: {test.nnz}")

    model = MatrixFactorizationSGD().fit(train, val = val)

    # the val plays are known at test time, so don't recommend them either
    k = 10
    recall, ndcg = ranking_metrics(model.predict(), train_val, test, k)
    base_recall, base_ndcg = ranking_metrics(popularity_scores(train_val), train_val, test, k)
    print(f"Most-played baseline: Recall@{k} {base_recall:.4f}, NDCG@{k} {base_ndcg:.4f}")
    print(f"SGD matrix factorization: Recall@{k} {recall:.4f}, NDCG@{k} {ndcg:.4f}")

if __name__ == '__main__':
    main()
