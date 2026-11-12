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
python3 daya_prep.py
```

5. Run the baseline recommender. This currently calles the most-played baseline.

```
python3 baselines.py
```

6. Train the SGD matrix factorization model and compare it to the most-played baseline:

```
python3 sgd.py
```

### Optimization Method

Since play counts are implicit feedback, `sgd.py` fits a binary preference weighted by a confidence score, following Hu, Koren & Volinsky (2008). For user u and track i the model predicts b_i + p_u^T q_i and minimizes

```
sum_(u, i) c_ui (r_ui - b_i - p_u^T q_i)^2 + reg (||p_u||^2 + ||q_i||^2 + b_i^2)
```

Played tracks have r_ui = 1 and c_ui = 1 + alpha log(1 + play count). A missing entry isn't evidence of dislike, so unplayed tracks get r_ui = 0 with the lowest confidence, c_ui = 1. Each epoch visits every played entry once in random order and samples 4 unplayed tracks per played entry, taking one gradient step per entry. To change how preference is measured, edit `confidence_from_counts`.

### Evaluation

We hold out 20% of each user's tracks for testing and 10% of the remainder for validation. Validation NDCG@10 drives early stopping and hyperparameter choice. Recall@k and NDCG@k are computed on tracks the user hasn't already played in training. Held-out tracks with no training plays are excluded, since no collaborative method can recommend them.

Mean over 5 random splits (`Recall@k` divides by min(k, # of held-out tracks)):

| Method | Recall@10 | NDCG@10 |
| --- | --- | --- |
| Random | 0.035 | 0.034 |
| Most-played | 0.325 | 0.349 |
| SGD matrix factorization | 0.762 | 0.773 |

The current dataset has only 11 users, so each user moves these metrics by a noticeable amount.

### Visualization

Regenerate the figures in `figures/` (this retrains the model on each split, about 2 minutes):

```
python3 visualize.py
```

A track is identified by its (artist, title) pair. Keying on the title alone merged unrelated songs, such as 46 different artists' "Intro":

![Titles shared by the most artists](figures/merged_titles.png)

Training loss falls steadily, while validation NDCG peaks and then declines as the model overfits, so we keep the best epoch:

![Training curves](figures/training_curves.png)

![Model comparison](figures/model_comparison.png)

To watch SGD itself, render an animation of one training run (about 40 seconds):

```
python3 visualize.py --animate
```

The left panel shows one user and a sample of tracks in factor space, snapshotted 6 times per epoch. Since a prediction is b_i + p_u^T q_i, the x-axis is the user's final factor direction, so tracks further right are favored for that user. Each update pulls the user and a played track together, or pushes a sampled unplayed track away. Over the epochs the user's played tracks (orange) gather around the user. The right panel shows the loss falling. It drops in steps because each entry is revisited only once per epoch.

![SGD training animation](figures/sgd_training.gif)