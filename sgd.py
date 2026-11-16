"""
This module trains the matrix factorization recommender with stochastic gradient descent.

Play counts are implicit feedback: a play shows interest, but a missing entry doesn't show dislike. Following
Hu, Koren & Volinsky (2008), "Collaborative Filtering for Implicit Feedback Datasets", we fit a binary preference
p_ui = 1 if user u played track i (else 0), weighted by a confidence c_ui that grows with play count r_ui:

    min_(x, y)  sum_(u, i) c_ui (p_ui - x_u^T y_i)^2 + lambda (sum_u ||x_u||^2 + sum_i ||y_i||^2)

The sum runs over every (user, track) pair, played or not, which is what separates this from explicit-feedback
matrix factorization. We use the paper's log-scaled confidence, c_ui = 1 + alpha log(1 + r_ui / epsilon), so an
unplayed track has c_ui = 1.

The paper notes that the m * n terms can't be summed one by one, but split as
    sum_i c_ui (p_ui - x_u^T y_i)^2 = x_u^T (Y^T Y) x_u + sum_(i played) [c_ui (1 - x_u^T y_i)^2 - (x_u^T y_i)^2]
so the exact loss and its gradient cost O(nnz f + (m + n) f^2). The paper minimizes this with alternating least
squares; here we minimize it with SGD over users, taking one exact gradient step on each user's row of the loss.
"""
import numpy as np
from pathlib import Path
from scipy.sparse import load_npz, csr_matrix
from utils.evaluation_utils import split_holdout, popularity_scores, ranking_metrics

DATA_ROOT = Path(__file__).resolve().parent
MATRIX_PATH = DATA_ROOT / 'data' / 'processed' / 'user_track_matrix.npz'

def confidence_from_counts(play_counts, alpha = 1.0, epsilon = 1.0):
    """ Map raw play counts to confidence weights, c = 1 + alpha log(1 + r / epsilon) (eq. 6 of the paper). """

    return 1 + alpha * np.log1p(play_counts / epsilon)


def implicit_loss(user_factors, track_factors, confidence, reg, users = None):
    """
    The paper's weighted loss (eq. 3) over every track for the given users (all users by default), and its gradients.

    confidence is a sparse user-track matrix holding c_ui on played entries; every other entry has p_ui = 0, c_ui = 1.
    Returns (loss, gradient wrt user_factors[users], gradient wrt track_factors). With a subset of users, the track
    regularizer is scaled by len(users) / m, so the losses over a partition of the users sum to the full loss.
    """

    m = user_factors.shape[0]
    if users is None:
        users = np.arange(m)
    X, Y = user_factors[users], track_factors
    C = confidence[users]
    reg_frac = len(users) / m

    # x_u^T y_i on the played entries only
    rows, cols = C.nonzero()
    c = np.asarray(C[rows, cols]).ravel()
    scores = np.einsum('ij,ij->i', X[rows], Y[cols])

    # every entry contributes (x_u^T y_i)^2 as if unplayed, then played entries swap that for c (1 - x_u^T y_i)^2
    YtY = Y.T @ Y
    loss = np.sum((X @ YtY) * X) + np.sum(c * (1 - scores) ** 2 - scores ** 2)
    loss += reg * (np.sum(X ** 2) + reg_frac * np.sum(Y ** 2))

    # d/ds of the per-entry loss is 2 c (s - p) = 2 s + 2 [(c - 1) s - c] on played entries
    E = csr_matrix(((c - 1) * scores - c, (rows, cols)), shape = C.shape)
    grad_X = 2 * (X @ YtY + E @ Y + reg * X)
    grad_Y = 2 * (Y @ (X.T @ X) + E.T @ X + reg * reg_frac * Y)

    return loss, grad_X, grad_Y


class MatrixFactorizationSGD:
    """ Implicit-feedback matrix factorization (Hu, Koren & Volinsky 2008), fit one user at a time. """

    def __init__(self, n_factors = 8, learning_rate = 0.001, lr_decay = 1.0, reg = 30.0, alpha = 1.0, epsilon = 1.0,
                 seed = 0):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.lr_decay = lr_decay
        self.reg = reg
        self.alpha = alpha
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def loss(self):
        """ The full objective on the training data. """

        return implicit_loss(self.user_factors, self.track_factors, self.confidence, self.reg)[0]

    def _run_epoch(self, lr, on_progress = None, progress_every = 1):
        """ Visit every user once in random order, stepping down the gradient of that user's row of the loss. """

        for user in self.rng.permutation(self.user_factors.shape[0]):
            self.n_steps += 1
            users = np.array([user])
            _, grad_X, grad_Y = implicit_loss(self.user_factors, self.track_factors, self.confidence, self.reg, users)
            self.user_factors[users] -= lr * grad_X
            self.track_factors -= lr * grad_Y

            if on_progress is not None and self.n_steps % progress_every == 0:
                on_progress(self, self.loss())

        return self.loss()

    def fit(self, train, n_epochs = 300, val = None, k = 10, patience = None, on_progress = None, progress_every = 1):
        """
        Train on a sparse user-track matrix, recording val Recall@k and NDCG@k per epoch if a val matrix is given.
        With patience set, stop once val NDCG@k hasn't improved for that many epochs and keep the best epoch. It is
        off by default: with 11 users, val NDCG is noisy enough that early peaks are mostly luck.
        If given, on_progress(model, loss) is called every progress_every user steps (counted across epochs), e.g. to animate training.
        """

        m, n = train.shape
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = self.rng.normal(0, scale, (m, self.n_factors))
        self.track_factors = self.rng.normal(0, scale, (n, self.n_factors))

        self.confidence = csr_matrix(train, dtype = float, copy = True)
        self.confidence.data = confidence_from_counts(self.confidence.data, self.alpha, self.epsilon)

        best_ndcg, best_params, stale_epochs = -np.inf, None, 0
        self.n_steps = 0
        lr = self.learning_rate
        self.history = [] # per-epoch loss and val metrics, for plotting

        for epoch in range(n_epochs):
            loss = self._run_epoch(lr, on_progress, progress_every)
            lr *= self.lr_decay
            if not np.isfinite(loss):
                raise FloatingPointError(f"Loss diverged at epoch {epoch + 1}; lower learning_rate")

            if val is None:
                self.history.append({'epoch': epoch + 1, 'loss': loss})
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}: loss {loss:.1f}")
                continue

            recall, ndcg = ranking_metrics(self.predict(), train, val, k)
            self.history.append({'epoch': epoch + 1, 'loss': loss, 'val_recall': recall, 'val_ndcg': ndcg})
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}: loss {loss:.1f}, val Recall@{k} {recall:.4f}, val NDCG@{k} {ndcg:.4f}")

            if patience is None:
                continue
            if ndcg > best_ndcg:
                best_ndcg, stale_epochs = ndcg, 0
                best_params = (self.user_factors.copy(), self.track_factors.copy())
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        if best_params is not None:
            self.user_factors, self.track_factors = best_params

        return self

    def predict(self):
        """ Return the m by n matrix of predicted preferences x_u^T y_i. """

        return self.user_factors @ self.track_factors.T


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
