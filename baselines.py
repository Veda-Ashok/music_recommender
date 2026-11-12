"""
This module defines some basic baselines for the recommendation system.
"""

import pandas as pd
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = DATA_ROOT / 'data' / 'processed' / 'agg_play_counts.csv'

def recommend_most_played(play_counts, n = 10):
    """ Basic recommender using songs with most plays. """

    grouped_data = play_counts.groupby(['Artist', 'Track'])['play_count']
    total_per_track = grouped_data.sum()
    most_played = total_per_track.sort_values(ascending = False)

    return most_played.head(n)


def main():
    play_counts = pd.read_csv(PROCESSED_DATA_PATH)
    most_played = recommend_most_played(play_counts, n = 5)
    print(most_played)

if __name__ == '__main__':
    main()