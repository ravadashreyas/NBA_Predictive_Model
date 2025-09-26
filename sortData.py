import pandas as pd
import joblib
import tensorflow as tf
from pandasql import sqldf

def sortData ():
    nba = pd.read_csv("csv/game.csv")
    nba.columns = nba.columns.str.strip()

    nba['game_date'] = pd.to_datetime(nba['game_date'])

    nba['month'] = nba['game_date'].dt.month
    nba['day_of_week'] = nba['game_date'].dt.dayofweek
    nba['day_of_year'] = nba['game_date'].dt.dayofyear

    home_stats = nba[['season_id','game_date','game_id','team_id_home','fgm_home','fg_pct_home','fg3m_home','fg3_pct_home','ftm_home','ft_pct_home','oreb_home','dreb_home','reb_home','ast_home','stl_home','blk_home','tov_home','pf_home','pts_home','plus_minus_home']]
    away_stats = nba[['season_id','game_date','game_id','team_id_away','fgm_away','fg_pct_away','fg3m_away','fg3_pct_away','ftm_away','ft_pct_away','oreb_away','dreb_away','reb_away','ast_away','stl_away','blk_away','tov_away','pf_away','pts_away','plus_minus_away']]

    statsHome = [
        'fgm_home', 'fg_pct_home', 'fg3m_home', 'fg3_pct_home', 'ftm_home', 
        'ft_pct_home', 'oreb_home', 'dreb_home', 'reb_home', 'ast_home', 
        'stl_home', 'blk_home', 'tov_home', 'pf_home', 'pts_home', 'plus_minus_home'
    ]
    statsAway = [
        'fgm_away', 'fg_pct_away', 'fg3m_away', 'fg3_pct_away', 'ftm_away', 
        'ft_pct_away', 'oreb_away', 'dreb_away', 'reb_away', 'ast_away', 
        'stl_away', 'blk_away', 'tov_away', 'pf_away', 'pts_away', 'plus_minus_away'
    ]

    stats_away_10avg = [f'{col}_10avg' for col in statsAway]
    stats_home_10avg = [f'{col}_10avg' for col in statsHome]

    stats_away_seasonavg = [f'{col}_seasonavg' for col in statsAway]
    stats_home_seasonavg = [f'{col}_seasonavg' for col in statsHome]

    home_stats = home_stats.sort_values(['team_id_home','season_id','game_date'])
    away_stats = away_stats.sort_values(['team_id_away','season_id','game_date'])


    for word in statsHome:
        word_avg = word + "_10avg"
        home_stats[word_avg] = home_stats.groupby(['season_id','team_id_home'])[word].rolling(window=10, min_periods=10).mean().shift(1).reset_index(level=[0,1], drop=True)
        
    for word in statsHome:
        word_avg = word + "_seasonavg"
        home_stats[word_avg] = home_stats.groupby(['season_id','team_id_home'])[word].expanding().mean().shift(1).reset_index(level=[0,1], drop=True)

    for word in statsAway:
        word_avg = word + "_10avg"
        away_stats[word_avg] = away_stats.groupby(['season_id','team_id_away'])[word].rolling(window=10, min_periods=10).mean().shift(1).reset_index(level=[0,1], drop=True)

    for word in statsAway:
        word_avg = word + "_seasonavg"
        away_stats[word_avg] = away_stats.groupby(['season_id','team_id_away'])[word].expanding().mean().shift(1).reset_index(level=[0,1], drop=True)

    nba_statsHome = home_stats.sort_values('game_date')
    nba_statsAway = away_stats.sort_values('game_date')


    nba_stats = pd.concat([nba_statsHome, nba_statsAway], axis=1)

    avg_cols = [c for c in nba_stats.columns if c.endswith('_10avg')]
    nba = nba.join(nba_stats[avg_cols])

    avg_cols = [c for c in nba_stats.columns if c.endswith('_seasonavg')]
    nba = nba.join(nba_stats[avg_cols])

    rows_with_nan = nba[nba.isnull().any(axis=1)]

    nba = nba.sort_values('game_date')

    nba = nba.dropna()

    expected_feats = stats_home_10avg + stats_away_10avg + stats_home_seasonavg + stats_away_seasonavg

    return nba, expected_feats