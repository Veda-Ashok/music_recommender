# Music Recommendation System

This project optimizes a music recommendation using the matrix factorization method, inspired by the Netflix Prize problem. The goal is to learn user music preferences based on listening histroies and recommend tracks that each user are likely to enjoy.

The system currently measures user preference based on play counts. Our final strategy to measure user preference is still in work.

### Data

The main dataset is the full [Last.fm 1K dataset](https://zenodo.org/records/6090214): every scrobble from 992 users, with a timestamp per listen. We preprocess it into the total number of times each user played each track. After cleaning, the matrix is 992 users × 1,498,705 tracks with 4,611,744 nonzero entries. Earlier experiments used an 11-user sample from Kaggle; those results are kept below for reference.

The preprocessing pipeline (`data_prep_1k.py`):

1. Loads the raw Last.fm 1K TSV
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

3. Download the Last.fm 1K dataset from Zenodo: https://zenodo.org/records/6090214

Extract the archive and move `userid-timestamp-artid-artname-traid-traname.tsv` into `data/raw/`.

(The earlier 11-user sample is on Kaggle: https://www.kaggle.com/datasets/harshal19t/lastfm-dataset/data. Prepare it with `data_prep_kaggle.py`.)

4. Run the data preparation pipeline. It writes the matrix and index maps to `data/processed/1k/`:

```
python3 data_prep_1k.py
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

### Results on Last.fm 1K

5-fold cross-validation on the full dataset (992 users, 1.5M tracks, 4.6M played entries) with the default model settings, mean ± std over folds (`python3 -u evaluation.py`). SGD's budget is 75 epochs and ALS's is 15 sweeps. The figures are in `figures/1k_final/`, and the numbers below are read from them.

| Method | NDCG@10 | Recall@10 | Best step (mean / budget) |
| --- | --- | --- | --- |
| HKV ALS | **0.246 ± 0.002** | 0.004 | 13 / 15 |
| SGD MF (paper loss) | 0.243 ± 0.003 | 0.004 | 60 / 75 |
| KNN Binary | 0.238 ± 0.004 | **0.007** | — |
| KNN | 0.227 ± 0.002 | 0.005 | — |
| Most Played | 0.073 ± 0.005 | 0.001 | — |
| Random | 0.000 | 0.000 | — |

HKV ALS and paper-loss SGD minimize the same objective and end within 0.8% of each other's training loss, so their NDCG@10 is close. ALS edges ahead and refits roughly 20× faster. KNN Binary is just behind the factor models on NDCG@10 but has the best Recall@10. Every collaborative method beats the popularity baseline by more than 3×.

Runtime per step reverses compared with the 11-user sample. From the earlier CARC run on the same data (`eval_20261203_1327.log`, 16 cores):

| Model | ms/step |
| --- | --- |
| SGD MF (paper loss) | 73,429 ± 295 |
| HKV ALS | 28,580 ± 286 |

Each SGD user step updates the entire track matrix Y, so an epoch costs about users × tracks × f. That is small with 11 users but large with 992 users and 1.5M tracks. ALS forms YᵀY once per half-sweep and then solves a small f × f system per user and per track, so its cost grows with users + tracks plus played entries.

Training loss on a log scale, the share of the budget used, and estimated cumulative FLOPs. ALS levels off within about 10 sweeps and 20 billion FLOPs. SGD's loss briefly rises over the first 3 epochs, then drops and flattens after about 20 epochs, using roughly 10⁴ billion FLOPs in all:

![Loss curves (1K)](figures/1k_final/loss_curves.png)

Validation NDCG@10 and Recall@10 plateau after about 25 SGD epochs and 8 ALS sweeps. Dots mark each fold's best step:

![Training curves (1K)](figures/1k_final/training_curves.png)

![Model comparison (1K)](figures/1k_final/model_comparison.png)

![Test NDCG@10 by fold (1K)](figures/1k_final/fold_heatmap.png)

![NDCG@k and Recall@k (1K)](figures/1k_final/metrics_at_k.png)

ALS matches SGD's accuracy at a fraction of the refit time. Both pick a best step late in their budget:

![Refit time and best step (1K)](figures/1k_final/efficiency.png)

Both factor models recommend popular tracks: their top-10 tracks have about 175–180 training listeners on average, against 26 for the tracks users actually went on to play. Each covers only about 720 distinct tracks across all users, while KNN Binary covers 3,570 and KNN 2,719:

![Popularity bias (1K)](figures/1k_final/popularity_bias.png)

![Overlap of top-10 lists (1K)](figures/1k_final/recommendation_overlap.png)

![Confidence weighting (1K)](figures/1k_final/confidence_weighting.png)

An earlier run with tuned overrides (SGD alpha = 40, ALS alpha = 5) is in `figures/1k/`. ALS scored 0.243 there, but SGD dropped to 0.106, so the default settings are the ones reported above.

### Evaluation

We evaluate with 5-fold cross-validation (`kfold_splits`) in `evaluation.py`, using the same play-count matrix as `sgd.py` and the ALS scripts (`user_track_matrix.npz`). Each user's played tracks are shuffled and dealt evenly across 5 folds. Each fold is the test set once, while the model trains on the other 4, so every played entry is tested exactly once and every user has about 20% of their tracks held out each time. Within each round, 10% of the training entries are held out as validation. We pick the epoch or ALS sweep with the best validation NDCG@10, then refit that many steps on all non-test data. SGD is capped at 75 epochs (300 in the 11-user runs) and ALS at 15 sweeps (native budgets; an ALS sweep is not an SGD epoch). Preference is binary; confidence uses the paper's log form, `c_ui = 1 + alpha log(1 + plays / epsilon)`.

Recall@k is hits / (held-out tracks for that user). NDCG@10 is the primary ranking metric. Held-out tracks with no training plays are excluded, since no collaborative method can recommend them. Most of these are tracks only one user ever played, and they make up about 43% of entries.

Earlier results on the 11-user Kaggle sample, mean ± std over 5 folds:

| Method | NDCG@10 | Best step | Refit time (s) |
| --- | --- | --- | --- |
| Random | 0.030 ± 0.026 | — | — |
| Most-played | 0.340 ± 0.030 | — | — |
| KNN | 0.393 ± 0.039 | — | — |
| KNN Binary | 0.904 ± 0.026 | — | — |
| SGD MF (Hu et al. loss) | 0.846 ± 0.085 | 120 ± 119 | 9.2 ± 8.6 |
| HKV ALS | **0.874 ± 0.060** | 4.8 ± 2.8 | 6.6 ± 3.9 |
| ALS (original SGD objective) | 0.745 ± 0.102 | 4.6 ± 4.5 | 15.7 ± 17.9 |

HKV ALS is the ALS solver of the same paper loss as `sgd.py`. It edges SGD on NDCG@10 and refits faster. ALS for the original SGD-style objective (item bias, log-play confidence without `epsilon`) is weaker here. The current dataset has only 11 users, so each user moves these metrics by a noticeable amount. SGD's selected epoch is especially noisy.

### Visualization

Every run of `evaluation.py` also regenerates the figures in `figures/1k/` from that run's folds (`visualization.py`). The sampled-loss SGD is still trained and summarized, but it is left out of the figures unless asked for:

```
python3 evaluation.py                    # metrics, all figures, and the training GIFs
python3 evaluation.py --include-sampled  # also plot the sampled-loss SGD and animate it
python3 evaluation.py --skip-gifs        # skip the animations, which retrain SGD and ALS
python3 evaluation.py --no-plots         # metrics only
```

On the 11-user sample a full run took about 9 minutes; on the full 1K dataset it takes about 12.5 hours. Training figures use the training split of all 5 folds (thin lines are folds, bold lines the mean). Test figures use every fold.

The figures below, directly in `figures/`, are from the earlier 11-user Kaggle sample.

#### Data

Eleven users with very different activity, a long tail of tracks, and little overlap between users. Two-thirds of tracks have a single listener, which no collaborative method can recommend:

![Dataset overview](figures/dataset_overview.png)

A track is identified by its (artist, title) pair. Keying on the title alone merged unrelated songs, such as 46 different artists' "Intro":

![Titles shared by the most artists](figures/merged_titles.png)

85% of played entries are a single play, so the log confidence stays below about 4 for 99.9% of entries, while the paper's linear form would weight repeats up to hundreds of times more:

![Confidence weighting](figures/confidence_weighting.png)

Held-out tracks with no training plays are not scored, which drops a different share for each user:

![Evaluation splits](figures/evaluation_splits.png)

#### Training

Paper-loss SGD and HKV ALS minimize the same objective. ALS gets there in about 4 sweeps; SGD needs about 100 epochs and ends within 0.2%. ALS for the original SGD-style objective is still falling at 15 sweeps:

![Loss curves](figures/loss_curves.png)

Loss, validation NDCG@10 and validation Recall@10 for each model. Dots mark each fold's best step, which is the step count refit on all non-test data. SGD's best epoch is noisy because validation NDCG plateaus after about 40 epochs:

![Training curves](figures/training_curves.png)

#### Evaluation

![Model comparison](figures/model_comparison.png)

![Test NDCG@10 by fold](figures/fold_heatmap.png)

![NDCG@k and Recall@k](figures/metrics_at_k.png)

Paper-loss SGD and HKV ALS hold up on light users; the popularity baselines do not:

![Per-user NDCG@10](figures/per_user_ndcg.png)

![Refit time and best step](figures/efficiency.png)

How popular each method's recommendations are, compared with the tracks users actually went on to play, and how many distinct tracks each recommends across all users:

![Popularity bias](figures/popularity_bias.png)

![Overlap of top-10 lists](figures/recommendation_overlap.png)

#### Animations

The left panel shows one user and a sample of tracks in factor space. A prediction is \(x_u^\top y_i\), so the x-axis is the user's final factor direction and tracks further right are favored for that user. SGD snapshots every 3 epochs; ALS snapshots every sweep. Played tracks (orange) separate from the rest as the loss on the right falls.

![SGD training animation](figures/sgd_training.gif)

![HKV ALS training animation](figures/als_training.gif)

`visualize.py` can still render one animation on its own (`python3 visualize.py --animate` or `--animate-als`). Running it without a flag overwrites `training_curves.png` and `model_comparison.png` with its older single-fold versions, so prefer `evaluation.py`.
