import pandas as pd #type: ignore
from typing import Dict, List, Tuple, Any

from database import db

def ratings_to_df(ratings: Dict[str, float], records: Dict[str, Any], season: int, week: int) -> pd.DataFrame:
    """
    Convert ratings and records to a DataFrame for database upload.
    Args:
        ratings: Dict of team name to rating.
        records: Dict of team name to (wins, losses).
        season: int, season year
        week: int, week number
    Returns:
        DataFrame with columns: team, rating, wins, losses, record, season, week
    """
    data = []
    for team in ratings.keys():
        if team != "fcs":
            wins = records[team][0]
            losses = records[team][1]
            ties = records[team][2]
            rating = ratings[team]
            # Convert numpy array to float if needed
            if hasattr(rating, "item"):
                rating = float(rating.item())
            else:
                rating = float(rating)
            if week is None:
                week = 0
            data.append({
                'team': team,
                'rating': rating,
                'wins': wins,
                'losses': losses,
                'ties': ties,
                'season': season,
                'week': week
            })
        else:
            print("Skipping fcs team")
    return pd.DataFrame(data)

def insert_model_results_to_db(ratings_df: pd.DataFrame, staging: bool = False) -> int:
    """
    Upsert one run's ratings into the `ratings` table, keyed on (team, season, week): every
    other column (rating, wins, losses, ties) is updated on conflict, so re-running a week is
    idempotent.
    Args:
        ratings_df: DataFrame from ratings_to_df (team, rating, wins, losses, ties, season, week).
        staging: a staging run writes nothing. The old ratings_test staging table does not
            exist on D1, so --staging now only computes and logs ratings (main.py does not call
            this at all for a staging run; the flag is kept so an accidental call is harmless).
    Returns:
        int: the number of rows written (0 for staging).
    """
    if staging:
        print("insert_model_results_to_db: staging run, so no ratings rows are written.")
        return 0
    return db.upsert("ratings", ratings_df, ["team", "season", "week"])
