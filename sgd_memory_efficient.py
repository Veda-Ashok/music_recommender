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
MATRIX_PATH = DATA_ROOT / 'data' / 'processed' / '1k' / 'user_track_matrix.npz'

def confidence_from_counts(play_counts, alpha = 1.0, epsilon = 1.0):
    """ Map raw play counts to confidence weights, c = 1 + alpha log(1 + r / epsilon) (eq. 6 of the paper). """

    return 1 + alpha * np.log1p(play_counts / epsilon)

def implicit_loss(user_factors, track_factors, confidence, reg, users = None, grad_X = None, grad_Y = None):
    """
    The paper's weighted loss (eq. 3) over every track for the given users (all users by default), and its gradients.

    confidence is a sparse user-track matrix holding c_ui on played entries; every other entry has p_ui = 0, c_ui = 1.
    Returns (loss, gradient wrt user_factors[users], gradient wrt track_factors). With a subset of users, the track
    regularizer is scaled by len(users) / m, so the losses over a partition of the users sum to the full loss.
    """

    m = user_factors.shape[0]
    if users is None:
        users = np.arange(m)
    if np.isscalar(users):
        users = np.array([users])
    X, Y = user_factors[users], track_factors
    C = confidence[users]
    reg_frac = len(users) / m

    # x_u^T y_i on the played entries only
    rows, cols = C.nonzero()
    c = C.data
    scores = np.einsum('ij,ij->i', X[rows], Y[cols])

    # every entry contributes (x_u^T y_i)^2 as if unplayed, then played entries swap that for c (1 - x_u^T y_i)^2
    YtY = Y.T @ Y
    loss = np.sum((X @ YtY) * X) + np.sum(c * (1 - scores) ** 2 - scores ** 2)
    loss += reg * (np.sum(X ** 2) + reg_frac * np.sum(Y ** 2))

    correction = (c - 1) * scores - c

    if grad_X is None:
        grad_X = np.empty_like(X) # only allocate memory when needed
    
    if grad_Y is None:
        grad_Y = np.empty_like(Y)

    grad_X[:] = 2 * (X @ YtY + reg * X)
    grad_Y[:] = 2 * (Y @ (X.T @ X) + reg * reg_frac * Y)
    np.add.at(grad_X, rows, 2 * correction[:, None] * Y[cols]) # add unplayed track correction to user gradients directly
    np.add.at(grad_Y, cols,  2 * correction[:, None] * X[rows])

    return loss, grad_X, grad_Y


# per-loss defaults for any hyperparameter left as None. 'sampled' keeps the original settings from before the
# paper's loss was added; 'paper' needs a far smaller learning rate since each step sums over a whole user's row
LOSS_DEFAULTS = {
    'paper': {'n_factors': 8, 'learning_rate': 0.001, 'lr_decay': 1.0, 'reg': 30.0,
              'n_epochs': 300, 'patience': None, 'progress_every': 1}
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
                 alpha = 1.0, epsilon = 1.0, seed = 0):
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
        self.rng = np.random.default_rng(seed)

    def loss(self):
        """ The paper's full objective on the training data (only defined for loss = 'paper'). """

        if self.loss_type != 'paper':
            raise ValueError("loss() is the paper's exact objective; for 'sampled', see the per-epoch loss in history")
        return implicit_loss(self.user_factors, self.track_factors, self.confidence, self.reg)[0]

    def _run_epoch_old(self, lr, on_progress = None, progress_every = 1):
        """ Visit every user once in random order, stepping down the gradient of that user's row of the loss. """
        grad_X = np.empty((1, self.n_factors))
        grad_Y = np.empty_like(self.track_factors)
        for user in self.rng.permutation(self.user_factors.shape[0]):
            self.n_steps += 1
            
            _, grad_X, grad_Y = implicit_loss(self.user_factors, self.track_factors, self.confidence, self.reg, users = user, grad_X = grad_X, grad_Y = grad_Y)
            grad_X *= lr
            grad_Y *= lr
            self.user_factors[user] -= grad_X[0]
            self.track_factors -= grad_Y

            if on_progress is not None and self.n_steps % progress_every == 0:
                on_progress(self, self.loss())

        return self.loss()
    
    def _run_epoch(self, lr, on_progress = None, progress_every = 1):
        """ Visit every user once in random order, stepping down the gradient of that user's row of the loss. """
        X = self.user_factors
        Y = self.track_factors
        C = self.confidence
        reg = self.reg
        m = X.shape[0]

        grad_X = np.empty((1, self.n_factors))
        grad_Y = np.empty_like(Y)
        Y_t_Y = np.empty((self.n_factors, self.n_factors))
        for user in self.rng.permutation(m):
            self.n_steps += 1
            Y_t_Y[:] = Y.T @ Y
            x = X[user:user + 1]
            c_row = C.getrow(user)
            cols = c_row.indices
            c = c_row.data

            scores = Y[cols] @ x[0]

            grad_X[0] = 2 * (x[0] @ Y_t_Y + reg * x[0]) # direct gradient calculations instead of repeated calls to implicit_loss() (quicker!)

            correction = (c-1) * scores - c

            grad_Y[:] = 2 * (Y @ (x.T @ x) + reg / m * Y)

            if len(cols):
                grad_X[0] += 2 * (correction[:, None] * Y[cols]).sum(axis = 0)
                np.add.at(grad_Y, cols, 2 * correction[:, None] * x[0])

            X[user] -= lr * grad_X[0]
            Y -= lr * grad_Y

            if (on_progress is not None and self.n_steps % progress_every == 0):
                on_progress(self, None)

        return self.loss()

    def fit(self, train, n_epochs = None, val = None, k = 10, patience = 'default', on_progress = None,
            progress_every = None, verbose = True):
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

        self.confidence = csr_matrix(train, dtype = float, copy = True)
        self.confidence.data = confidence_from_counts(self.confidence.data, self.alpha, self.epsilon)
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
                if verbose and (epoch + 1) % print_every == 0:
                    print(f"Epoch {epoch + 1}: loss {loss:.4g}")
                continue

            recall, ndcg = ranking_metrics(lambda start, end: self.predict(start, end), train, val, k, batch_size = 5)
            self.history.append({'epoch': epoch + 1, 'loss': loss, 'val_recall': recall, 'val_ndcg': ndcg})
            if verbose and (epoch + 1) % print_every == 0:
                print(f"Epoch {epoch + 1}: loss {loss:.4g}, val Recall@{k} {recall:.4f}, val NDCG@{k} {ndcg:.4f}")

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

    def predict(self, start, end):
        """ Return the m by n matrix of predicted preferences, b_i + x_u^T y_i (b_i = 0 for 'paper'). """

        return self.user_factors[start: end] @ self.track_factors.T # this is making a dense matrix. deal with this in evaluation script by processing batches.

def main():
    matrix = load_npz(MATRIX_PATH)
    train_val, test = split_holdout(matrix, holdout_frac = 0.2, seed = 0)
    train, val = split_holdout(train_val, holdout_frac = 0.1, seed = 1)
    print(f"Train: {train.nnz}, Val: {val.nnz}, Test: {test.nnz}")

    model = MatrixFactorizationSGD(loss = 'paper').fit(train, val = val)

    # the val plays are known at test time, so don't recommend them either
    # k = 10
    # recall, ndcg = ranking_metrics(model.predict(), train_val, test, k)
    # base_recall, base_ndcg = ranking_metrics(popularity_scores(train_val), train_val, test, k)
    # print(f"Most-played baseline: Recall@{k} {base_recall:.4f}, NDCG@{k} {base_ndcg:.4f}")
    # print(f"SGD matrix factorization: Recall@{k} {recall:.4f}, NDCG@{k} {ndcg:.4f}")

if __name__ == '__main__':
    main()
