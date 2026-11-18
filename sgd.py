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

Passing loss = 'sampled' instead trains the original loss: a per-track bias plus a few sampled unplayed tracks per
play in place of the sum over every pair, fit one entry at a time (see MatrixFactorizationSGD).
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


# per-loss defaults for any hyperparameter left as None. 'sampled' keeps the original settings from before the
# paper's loss was added; 'paper' needs a far smaller learning rate since each step sums over a whole user's row
LOSS_DEFAULTS = {
    'paper': {'n_factors': 8, 'learning_rate': 0.001, 'lr_decay': 1.0, 'reg': 30.0,
              'n_epochs': 300, 'patience': None, 'progress_every': 1},
    'sampled': {'n_factors': 16, 'learning_rate': 0.02, 'lr_decay': 0.95, 'reg': 0.01,
                'n_epochs': 30, 'patience': 5, 'progress_every': 1000},
}


class MatrixFactorizationSGD:
    """
    Implicit-feedback matrix factorization fit with SGD, using one of two losses:

    loss = 'paper' (default): the exact Hu, Koren & Volinsky (2008) objective over every (user, track) pair, with
        prediction x_u^T y_i, fit one exact gradient step per user.
    loss = 'sampled': the original loss, prediction b_i + p_u^T q_i with a per-track bias, fit one entry at a time:
            sum_(u, i) c_ui (r_ui - b_i - p_u^T q_i)^2 + reg (||p_u||^2 + ||q_i||^2 + b_i^2)
        over the played entries (r_ui = 1) plus negatives_per_positive sampled unplayed tracks per play
        (r_ui = 0, c_ui = 1), resampled each epoch.
    """

    def __init__(self, loss = 'paper', n_factors = None, learning_rate = None, lr_decay = None, reg = None,
                 alpha = 1.0, epsilon = 1.0, negatives_per_positive = 4, seed = 0):
        if loss not in LOSS_DEFAULTS:
            raise ValueError(f"loss must be one of {list(LOSS_DEFAULTS)}, got {loss!r}")
        defaults = LOSS_DEFAULTS[loss]
        self.loss_type = loss
        self.n_factors = defaults['n_factors'] if n_factors is None else n_factors
        self.learning_rate = defaults['learning_rate'] if learning_rate is None else learning_rate
        self.lr_decay = defaults['lr_decay'] if lr_decay is None else lr_decay
        self.reg = defaults['reg'] if reg is None else reg
        self.alpha = alpha
        self.epsilon = epsilon
        self.negatives_per_positive = negatives_per_positive # only used by the 'sampled' loss
        self.rng = np.random.default_rng(seed)

    def loss(self):
        """ The paper's full objective on the training data (only defined for loss = 'paper'). """

        if self.loss_type != 'paper':
            raise ValueError("loss() is the paper's exact objective; for 'sampled', see the per-epoch loss in history")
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

    def _sampled_step(self, user, track, target, confidence, lr):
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

    def _run_sampled_epoch(self, lr, on_progress = None, progress_every = 1000):
        """ Visit every played entry once in random order, with sampled negatives after each. """

        coo = self.confidence.tocoo()
        rows, cols, confidences = coo.row, coo.col, coo.data
        n_tracks = self.track_factors.shape[0]
        n_negatives = self.negatives_per_positive
        negatives = self.rng.integers(n_tracks, size = (len(rows), n_negatives))
        total_loss, chunk_start = 0.0, 0.0

        for step, idx in enumerate(self.rng.permutation(len(rows)), start = 1):
            self.n_steps += 1
            user = rows[idx]
            total_loss += self._sampled_step(user, cols[idx], 1.0, confidences[idx], lr)

            for track in negatives[idx]:
                while track in self.seen[user]: # resample so a played track is never treated as a negative
                    track = self.rng.integers(n_tracks)
                total_loss += self._sampled_step(user, track, 0.0, 1.0, lr)

            if on_progress is not None and self.n_steps % progress_every == 0:
                on_progress(self, (total_loss - chunk_start) / (progress_every * (1 + n_negatives)))
                chunk_start = total_loss

        return total_loss / (len(rows) * (1 + n_negatives))

    def fit(self, train, n_epochs = None, val = None, k = 10, patience = 'default', on_progress = None,
            progress_every = None):
        """
        Train on a sparse user-track matrix, recording val Recall@k and NDCG@k per epoch if a val matrix is given.
        With patience set, stop once val NDCG@k hasn't improved for that many epochs and keep the best epoch. By
        default it is off for 'paper' (with 11 users, val NDCG is noisy enough that early peaks are mostly luck) and
        5 for 'sampled'; pass None to turn it off.
        If given, on_progress(model, loss) is called every progress_every steps (counted across epochs), e.g. to
        animate training. A step is one user for 'paper' and one played entry, with its negatives, for 'sampled'.
        The epoch loss is the full objective for 'paper' and the mean weighted squared error per entry for 'sampled'.
        """

        defaults = LOSS_DEFAULTS[self.loss_type]
        n_epochs = defaults['n_epochs'] if n_epochs is None else n_epochs
        patience = defaults['patience'] if patience == 'default' else patience
        progress_every = defaults['progress_every'] if progress_every is None else progress_every

        m, n = train.shape
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = self.rng.normal(0, scale, (m, self.n_factors))
        self.track_factors = self.rng.normal(0, scale, (n, self.n_factors))
        self.track_bias = np.zeros(n) # stays zero for 'paper', which has no bias term

        self.confidence = csr_matrix(train, dtype = float, copy = True)
        self.confidence.data = confidence_from_counts(self.confidence.data, self.alpha, self.epsilon)
        if self.loss_type == 'sampled':
            self.seen = [set(self.confidence[user].indices.tolist()) for user in range(m)]
            run_epoch = self._run_sampled_epoch
        else:
            run_epoch = self._run_epoch

        best_ndcg, best_params, stale_epochs = -np.inf, None, 0
        self.n_steps = 0
        lr = self.learning_rate
        self.history = [] # per-epoch loss and val metrics, for plotting
        print_every = 10 if n_epochs >= 50 else 1

        for epoch in range(n_epochs):
            loss = run_epoch(lr, on_progress, progress_every)
            lr *= self.lr_decay
            if not np.isfinite(loss):
                raise FloatingPointError(f"Loss diverged at epoch {epoch + 1}; lower learning_rate")

            if val is None:
                self.history.append({'epoch': epoch + 1, 'loss': loss})
                if (epoch + 1) % print_every == 0:
                    print(f"Epoch {epoch + 1}: loss {loss:.4g}")
                continue

            recall, ndcg = ranking_metrics(self.predict(), train, val, k)
            self.history.append({'epoch': epoch + 1, 'loss': loss, 'val_recall': recall, 'val_ndcg': ndcg})
            if (epoch + 1) % print_every == 0:
                print(f"Epoch {epoch + 1}: loss {loss:.4g}, val Recall@{k} {recall:.4f}, val NDCG@{k} {ndcg:.4f}")

            if patience is None:
                continue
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
        """ Return the m by n matrix of predicted preferences, b_i + x_u^T y_i (b_i = 0 for 'paper'). """

        return self.user_factors @ self.track_factors.T + self.track_bias


def main(loss = 'paper'):
    matrix = load_npz(MATRIX_PATH)
    train_val, test = split_holdout(matrix, holdout_frac = 0.2, seed = 0)
    train, val = split_holdout(train_val, holdout_frac = 0.1, seed = 1)
    print(f"Train: {train.nnz}, Val: {val.nnz}, Test: {test.nnz}")

    model = MatrixFactorizationSGD(loss = loss).fit(train, val = val)

    # the val plays are known at test time, so don't recommend them either
    k = 10
    recall, ndcg = ranking_metrics(model.predict(), train_val, test, k)
    base_recall, base_ndcg = ranking_metrics(popularity_scores(train_val), train_val, test, k)
    print(f"Most-played baseline: Recall@{k} {base_recall:.4f}, NDCG@{k} {base_ndcg:.4f}")
    print(f"SGD matrix factorization: Recall@{k} {recall:.4f}, NDCG@{k} {ndcg:.4f}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss', choices = list(LOSS_DEFAULTS), default = 'paper')
    main(parser.parse_args().loss)
