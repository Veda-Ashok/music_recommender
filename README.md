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

### Optimization Method

### Evaluation