import argparse
import pandas as pd
import joblib
import tensorflow as tf
import os
from sortData import sortData

MODEL_DIR = "models"
DATA_FILE = "csv/game.csv"

stats_to_average = [
    'fgm', 'fg_pct', 'fg3m', 'fg3_pct', 'ftm', 'ft_pct',
    'oreb', 'dreb', 'reb', 'ast', 'stl', 'blk', 'tov', 'pf', 'pts', 'plus_minus'
]


def getTeamMap(df):
    if 'team_name_home' in df.columns and 'team_id_home' in df.columns:
        home_teams = df[['team_id_home', 'team_name_home']].drop_duplicates()
        away_teams = df[['team_id_away', 'team_name_away']].drop_duplicates()
        home_teams.columns = ['id', 'name']
        away_teams.columns = ['id', 'name']
        all_teams = pd.concat([home_teams, away_teams]).drop_duplicates().set_index('name')
        return all_teams['id'].to_dict()
    
    if 'team_abbr_home' in df.columns and 'team_id_home' in df.columns:
        home_teams = df[['team_id_home', 'team_abbr_home']].drop_duplicates()
        away_teams = df[['team_id_away', 'team_abbr_away']].drop_duplicates()
        home_teams.columns = ['id', 'name']
        away_teams.columns = ['id', 'name']
        all_teams = pd.concat([home_teams, away_teams]).drop_duplicates().set_index('name')
        return all_teams['id'].to_dict()
    raise RuntimeError('Could not build team map from CSV: required columns missing')


def buildFeatureRow(featured_df, home_id, away_id, game_date):

    home_latest = featured_df[((featured_df['team_id_home'] == home_id) | (featured_df['team_id_away'] == home_id)) & (featured_df['game_date'] < game_date)].sort_values('game_date', ascending=False).head(1)
    away_latest = featured_df[((featured_df['team_id_home'] == away_id) | (featured_df['team_id_away'] == away_id)) & (featured_df['game_date'] < game_date)].sort_values('game_date', ascending=False).head(1)

    if home_latest.empty or away_latest.empty:
        return None

    home_10avg = [f'{s}_home_10avg' for s in stats_to_average]
    away_10avg = [f'{s}_away_10avg' for s in stats_to_average]
    home_seasonavg = [f'{s}_home_seasonavg' for s in stats_to_average]
    away_seasonavg = [f'{s}_away_seasonavg' for s in stats_to_average]

    X_row = {}

    if home_latest['team_id_home'].iloc[0] == home_id:
        for col in home_10avg + home_seasonavg:
            X_row[col] = home_latest[col].values[0]
    else:
        for col in home_10avg + home_seasonavg:
            alt = col.replace('_home_', '_away_')
            X_row[col] = home_latest[alt].values[0]

    if away_latest['team_id_away'].iloc[0] == away_id:
        for col in away_10avg + away_seasonavg:
            X_row[col] = away_latest[col].values[0]
    else:
        for col in away_10avg + away_seasonavg:
            alt = col.replace('_away_', '_home_')
            X_row[col] = away_latest[alt].values[0]

    for stat in stats_to_average:
        X_row[f'{stat}_diff_10avg'] = X_row[f'{stat}_home_10avg'] - X_row[f'{stat}_away_10avg']
        X_row[f'{stat}_diff_seasonavg'] = X_row[f'{stat}_home_seasonavg'] - X_row[f'{stat}_away_seasonavg']

    feature_cols = home_10avg + away_10avg + home_seasonavg + away_seasonavg + [f'{s}_diff_10avg' for s in stats_to_average] + [f'{s}_diff_seasonavg' for s in stats_to_average]

    df_row = pd.DataFrame([X_row], columns=feature_cols)
    return df_row


def predictGame(home_team, away_team, date_str):
    scaler_path = os.path.join(MODEL_DIR, 'scaler.joblib')
    gb_path = os.path.join(MODEL_DIR, 'gb_model.joblib')
    tf_path = os.path.join(MODEL_DIR, 'tf_model.keras')

    if not (os.path.exists(scaler_path) and os.path.exists(gb_path) and os.path.exists(tf_path)):
        raise FileNotFoundError('Model artifacts not found in models/. Run trainModel.py first.')

    scaler = joblib.load(scaler_path)
    gb = joblib.load(gb_path)
    tf_model = tf.keras.models.load_model(tf_path)

    nba_all = pd.read_csv(DATA_FILE)
    nba_all.columns = nba_all.columns.str.strip()
    nba_processed, expected_feats = sortData()

    team_map = getTeamMap(nba_all)

    if home_team not in team_map or away_team not in team_map:
        raise KeyError(f"Team not found. Available teams (sample): {list(team_map.keys())[:10]}")

    home_id = team_map[home_team]
    away_id = team_map[away_team]
    game_date = pd.to_datetime(date_str)

    X_row_df = buildFeatureRow(nba_processed, home_id, away_id, game_date)
    if X_row_df is None:
        raise RuntimeError('Could not find historical data for one or both teams prior to date')

    X_row_df = X_row_df.apply(pd.to_numeric, errors='coerce')

    feat_names = getattr(scaler, 'feature_names_in_', None)
    if feat_names is not None:
        feat_names = list(feat_names)
        missing = [c for c in feat_names if c not in X_row_df.columns]
        if missing:
            raise RuntimeError(f"Missing required feature columns expected by scaler: {missing[:10]} (total {len(missing)})")
        X_row_df = X_row_df[feat_names]
    else:
        if X_row_df.shape[1] != scaler.scale_.shape[0]:
            raise RuntimeError(f"Feature count mismatch: row has {X_row_df.shape[1]} cols but scaler expects {scaler.scale_.shape[0]}")

    X_scaled = scaler.transform(X_row_df)
    gb_probs = gb.predict_proba(X_scaled)[0]
    tf_prob = tf_model.predict(X_scaled)[0][0]

    home_win_prob_gb = gb_probs[1]
    away_win_prob_gb = 1 - home_win_prob_gb

    home_win_prob_tf = tf_prob
    away_win_prob_tf = 1 - tf_prob

    return {
        'home': home_team,
        'away': away_team,
        'date': date_str,
        'gb_home_win_prob': float(home_win_prob_gb),
        'gb_away_win_prob': float(away_win_prob_gb),
        'tf_home_win_prob': float(home_win_prob_tf),
        'tf_away_win_prob': float(away_win_prob_tf)
    }


def main():
    parser = argparse.ArgumentParser(description='Predict a single NBA game using saved models')
    parser.add_argument('--home', required=False, help='Home team name (exact match to csv team_name fields)')
    parser.add_argument('--away', required=False, help='Away team name (exact match to csv team_name fields)')
    parser.add_argument('--date', required=False, help='Game date (YYYY-MM-DD)')
    args = parser.parse_args()

    if not args.home:
        args.home = input('Home team name: ').strip()
    if not args.away:
        args.away = input('Away team name: ').strip()
    if not args.date:
        args.date = input('Game date (YYYY-MM-DD): ').strip()

    try:
        result = predictGame(args.home, args.away, args.date)
    except Exception as e:
        print('Error:', e)
        return

    home = result['home']
    away = result['away']
    gb_home = result['gb_home_win_prob']
    gb_away = result['gb_away_win_prob']
    tf_home = result['tf_home_win_prob']
    tf_away = result['tf_away_win_prob']

    avg_home = (gb_home + tf_home) / 2.0
    avg_away = (gb_away + tf_away) / 2.0

    print(f"\nPrediction for {away} @ {home} on {result['date']}:\n")
    print(f"GradientBoosting -> {away}: {gb_away:.1%} | {home}: {gb_home:.1%}")
    print(f"TensorFlow      -> {away}: {tf_away:.1%} | {home}: {tf_home:.1%}")
    print(f"Average (GB+TF)  -> {away}: {avg_away:.1%} | {home}: {avg_home:.1%}")


if __name__ == '__main__':
    main()