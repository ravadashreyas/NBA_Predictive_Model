import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score
import joblib
import tensorflow as tf
from sortData import sortData
import os

def trainModel():
    nba, expected_feats = sortData() 

    seasonDic = {'Regular Season': 0,
                'Playoffs': 1,
                'All-Star': 2,
                'All Star': 2,
                'Pre Season': 3}

    nba['season_type_num'] = nba['season_type'].map(seasonDic)

    X = nba[expected_feats].apply(pd.to_numeric, errors='coerce')

    winDict = {'W': 1, 'L': 0}

    y = nba['wl_home'].map(winDict)

    stats_to_average = [
        'fgm', 'fg_pct', 'fg3m', 'fg3_pct', 'ftm', 'ft_pct', 
        'oreb', 'dreb', 'reb', 'ast', 'stl', 'blk', 'tov', 'pf', 'pts', 'plus_minus'
    ]

    for stat in stats_to_average:
        home_col_10avg = f'{stat}_home_10avg'
        away_col_10avg = f'{stat}_away_10avg'
        
        home_col_seasonavg = f'{stat}_home_seasonavg'
        away_col_seasonavg = f'{stat}_away_seasonavg'

        X[f'{stat}_diff_10avg'] = X[home_col_10avg] - X[away_col_10avg]
        X[f'{stat}_diff_seasonavg'] = X[home_col_seasonavg] - X[away_col_seasonavg]

    MODEL_DIR = "models"
    os.makedirs(MODEL_DIR, exist_ok=True)

    scaler = StandardScaler()


    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    
    model = GradientBoostingClassifier(random_state=42)

    model.fit(X_train_scaled, y_train)

    joblib.dump(model, os.path.join(MODEL_DIR, "gb_model.joblib"))

    model_tf = tf.keras.Sequential([
        tf.keras.Input(shape=(X_train_scaled.shape[1],)),
        
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3), 
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model_tf.compile(
        optimizer='adam',
        loss='binary_crossentropy', 
        metrics=['accuracy']
    )

    predictions = model.predict(X_test_scaled)

    early_stopping = EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True)

    history = model_tf.fit(
        X_train_scaled,
        y_train,
        epochs=50, 
        batch_size=32, 
        validation_data=(X_test_scaled, y_test),
        verbose=1, 
        callbacks=[early_stopping]
    )

    model_tf.save(os.path.join(MODEL_DIR, "tf_model.keras"))
    
    predictions_tf_prob = model_tf.predict(X_test_scaled)
    predictions_tf = (predictions_tf_prob > 0.5).astype(int) 

    loss_tf, accuracy_tf = model_tf.evaluate(X_test_scaled, y_test) 


    accuracy = accuracy_score(y_test, predictions)
    comparison = pd.DataFrame({'Actual': y_test, 'Predicted': predictions})


    print(f"Gradient Boosting Accuracy: {accuracy:.4f}")
    print(f"TensorFlow Neural Network Accuracy: {accuracy_tf:.4f}")
    
if __name__ == "__main__":  
    trainModel()


