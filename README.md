# Music Recommendation System

This project optimizes a music recommendation using the matrix factorization method, inspired by the Netflix Prize problem. The goal is to learn user music preferences based on listening histroies and recommend tracks that each user are likely to enjoy.

The system currently measures user preference based on play counts. Our final strategy to measure user preference is still in work.

### Data

The current implementation uses the Last.fm (1K) dataset. The raw data provides the datetime that a specific user listened to a song. We preprocess this data to find the total number of times a user listened to a song.

The preproceeing pipeline currently:

1. Loads the raw Last.fm data CSV
2. Cleans the data by removing any entries with missing usernames or track names
3. Aggregates each valid entry into total play counts of a song by each user
4. Builds a sparse user-track matrix with each entry being the play count for that track by that user

This pipeline may need to be updated if we decide to use a different dataset.


### Baselines

As a rudimentary baseline, we implement a recommender that recommends the top n overall most-played tracks across all users.

Other baselines we may consider are:

* Random Recommendation
* Similar Listening Patterns Across Users
* Genre-Based Recommendation (this would require some additional data processing and/or a new dataset with genre information)


### Getting Started

1. Clone the repository:

```
git clone <REPOSITORY>
cd music_recommender
```

2. Create a Python virtual environment and install dependencies:

```
python3 -m venv <VENV_NAME>
source <VENV_NAME>/bin/activate
pip3 install -r requirements.txt
```

3. Download the Last.fm dataset and move to data/raw/

Downlaod: https://www.kaggle.com/datasets/harshal19t/lastfm-dataset/data


4. Run the data preparation pipeline:

```
python3 data_prep.py
```

5. Run the baseline recommender. This currently calles the most-played baseline.

```
python3 baselines.py
```

6. Train the SGD matrix factorization model and compare it to the most-played baseline:

```
python3 sgd.py
```

Add `--loss sampled` to train the original loss instead: a per-track bias b_i plus 4 sampled unplayed tracks per play, fit one entry at a time (`MatrixFactorizationSGD(loss = 'sampled')` in code).

### Optimization Method

Since play counts are implicit feedback, `sgd.py` minimizes the loss from Hu, Koren & Volinsky (2008), [Collaborative Filtering for Implicit Feedback Datasets](https://yifanhu.net/PUB/cf.pdf). Each user u gets a vector x_u and each track i a vector y_i, the model predicts x_u^T y_i, and we minimize

```
sum_(u, i) c_ui (p_ui - x_u^T y_i)^2 + lambda (sum_u ||x_u||^2 + sum_i ||y_i||^2)
```

over every (user, track) pair, played or not. The preference p_ui is 1 if u played i and 0 otherwise. The confidence uses the paper's log scaling, c_ui = 1 + alpha log(1 + plays / epsilon), so an unplayed track has c_ui = 1: a missing entry counts as weak evidence of dislike, not none. To change how preference is measured, edit `confidence_from_counts`.

Summing all 11 x 76k terms one at a time is wasteful, so `implicit_loss` uses the paper's identity: treat every entry as unplayed, which costs x_u^T (Y^T Y) x_u per user, then correct only the played entries. That makes the exact loss and its gradient cost O(nnz f + (m + n) f^2). The paper minimizes the loss with alternating least squares. We minimize the same loss with SGD instead: each epoch visits users in random order and takes one gradient step on that user's row of the loss, which moves x_u and every y_i. After 300 epochs, SGD ends within 0.3% of the loss that 15 ALS sweeps reach.

Defaults (f = 8, alpha = 1, lambda = 30, learning rate 0.001, 300 epochs) were chosen by mean validation NDCG@10 over 5 splits. The paper's linear confidence, c_ui = 1 + 40 plays, scored worse here. Unlike the paper, the model has no track bias.

### Evaluation

We evaluate with 5-fold cross-validation (`kfold_splits`). Each user's played tracks are shuffled and dealt evenly across 5 folds. Each fold is the test set once, while the model trains on the other 4, so every played entry is tested exactly once and every user has about 20% of their tracks held out each time. Within each round, 10% of the training entries are held out as validation for the training curves. Validation NDCG@10 drives hyperparameter choice. With only 11 users it is too noisy for early stopping, so we keep the final epoch (`fit` still accepts `patience`). Recall@k and NDCG@k are computed on tracks the user hasn't already played in training. Held-out tracks with no training plays are excluded, since no collaborative method can recommend them. Most of these are tracks only one user ever played, and they make up about 43% of entries.

Mean over 5 folds (`Recall@k` divides by min(k, # of held-out tracks)):

| Method | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Random | 0.024 | 0.020 |
| Most-played | 0.322 | 0.332 |
| SGD matrix factorization (Hu et al. loss) | 0.885 | 0.886 |

The current dataset has only 11 users, so each user moves these metrics by a noticeable amount.

### Visualization

Regenerate the figures in `figures/` (this retrains the model on each fold, about 40 seconds):

```
python3 visualize.py
```

A track is identified by its (artist, title) pair. Keying on the title alone merged unrelated songs, such as 46 different artists' "Intro":

![Titles shared by the most artists](figures/merged_titles.png)

The loss levels off after about 120 epochs. Validation NDCG rises over the first 40 epochs, then stays flat, give or take noise:

![Training curves](figures/training_curves.png)

![Model comparison](figures/model_comparison.png)

To watch SGD itself, render an animation of one training run (about 20 seconds):

```
python3 visualize.py --animate
```

The left panel shows one user and a sample of tracks in factor space, snapshotted every 3 epochs. Since a prediction is x_u^T y_i, the x-axis is the user's final factor direction, so tracks further right are favored for that user. Each step pulls the user and their played tracks together and pushes every unplayed track toward a zero score. Over the epochs the user's played tracks (orange) separate from the rest. The right panel shows the full loss falling.

![SGD training animation](figures/sgd_training.gif)