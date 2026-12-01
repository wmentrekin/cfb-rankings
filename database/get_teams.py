from database.cfbd_http import cfbd_get
import pandas as pd # type: ignore
from dotenv import load_dotenv # type: ignore
import os

from database import db

def get_fbs_teams_by_year(year, week=None):
    """
    Fetch FBS teams for a given year from the College Football Data API.
    Args:
        year (int): Year of the season
        week (int, optional): Week number. Defaults to None.
    Returns:
        pd.DataFrame: DataFrame containing team information
    """
    API_KEY = os.getenv("API_KEY")
    BASE_URL = "https://api.collegefootballdata.com"
    url = f"{BASE_URL}/teams/fbs?year={year}"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    response = cfbd_get(url, headers=headers)
    teams = response.json()
    data = []
    for team in teams:
        location = team.get("location", {})
        data.append({
            'id': team.get('id'),
            'season': year,
            'school': team.get('school'),
            'mascot': team.get('mascot'),
            'abbreviation': team.get('abbreviation'),
            'alternateNames': team.get('alternateNames', []),
            'conference': team.get('conference'),
            'division': team.get('division'),
            'classification': team.get('classification'),
            'color': team.get('color'),
            'alternateColor': team.get('alternateColor'),
            'logos': team.get('logos', []),
            'twitter': team.get('twitter'),
            'stadium_id': location.get('id'),
            'name': location.get('name'),
            'city': location.get('city'),
            'state': location.get('state'),
            'zip': location.get('zip'),
            'countryCode': location.get('countryCode'),
            'timezone': location.get('timezone'),
            'latitude': location.get('latitude'),
            'longitude': location.get('longitude'),
            'elevation': location.get('elevation'),
            'capacity': location.get('capacity'),
            'constructionYear': location.get('constructionYear'),
            'grass': location.get('grass'),
            'dome': location.get('dome')
        })
    df = pd.DataFrame(data)
    df['alternateNames'] = df['alternateNames'].apply(lambda x: x if isinstance(x, list) else [])
    df['logos'] = df['logos'].apply(lambda x: x if isinstance(x, list) else [])
    df['grass'] = df['grass'].apply(lambda x: bool(x) if pd.notnull(x) else None)
    df['dome'] = df['dome'].apply(lambda x: bool(x) if pd.notnull(x) else None)
    return df

def load_teams_to_db(year, week=None):
    """
    Load FBS teams for a given year into the database.

    Upserts on the primary key (id, season), so re-running a season is safe: a repeat updates
    the stored rows instead of failing on a duplicate key (it used to be a pandas to_sql append).
    alternatenames and logos are lists (Postgres text[], D1 JSON text; see database/db.py).
    Args:
        year (int): Year of the season
        week (int, optional): Week number. Defaults to None.
    Returns:
        int: rows upserted.
    """
    load_dotenv()
    teams_df = get_fbs_teams_by_year(year, week)
    teams_df = teams_df.where(pd.notnull(teams_df), None)
    teams_df = teams_df.rename(columns={
        'alternateNames': 'alternatenames',
        'alternateColor': 'alternatecolor',
        'countryCode': 'countrycode',
        'constructionYear': 'constructionyear'
    })
    count = db.upsert("teams", teams_df, ["id", "season"])
    print(f"Teams for year {year} week {week} loaded into DB.")
    return count
