# train_models_simple.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

def main():
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    print("Loading and preprocessing data...")
    
    # Load data
    df = pd.read_csv('used_cars.csv')
    
    # Data cleaning
    df['price'] = df['price'].replace('[\$,]', '', regex=True).astype(float)
    df['milage'] = df['milage'].str.replace(' mi.', '').str.replace(',', '').astype(float)
    
    # Handle missing values
    df['fuel_type'].fillna('Unknown', inplace=True)
    df['clean_title'].fillna('No', inplace=True)
    df['int_col'].fillna('Unknown', inplace=True)
    df['ext_col'].fillna('Unknown', inplace=True)
    
    # Feature engineering
    df['car_age'] = 2024 - df['model_year']
    df['has_accident'] = df['accident'].apply(lambda x: 1 if 'accident' in str(x).lower() else 0)
    df['has_clean_title'] = df['clean_title'].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)
    
    # Extract engine power
    def extract_engine_power(engine_str):
        if isinstance(engine_str, str) and 'HP' in engine_str:
            try:
                return float(engine_str.split('HP')[0].strip())
            except:
                return None
        return None
    
    df['engine_power'] = df['engine'].apply(extract_engine_power)
    df['engine_power'].fillna(df['engine_power'].median(), inplace=True)
    
    # Prepare features
    features = ['brand', 'model_year', 'milage', 'fuel_type', 'transmission', 
               'car_age', 'has_accident', 'has_clean_title', 'engine_power']
    
    X = df[features]
    y = df['price']
    
    # One-hot encoding
    categorical_cols = ['brand', 'fuel_type', 'transmission']
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    feature_columns = X_encoded.columns.tolist()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=20),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'SVM': SVR(kernel='rbf'),
        'KNN': KNeighborsRegressor(n_neighbors=5),
        'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    }
    
    model_metrics = {}
    
    print("\nTraining models...")
    for name, model in models.items():
        print(f"Training {name}...")
        
        if name in ['SVM', 'KNN', 'Neural Network']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        model_metrics[name] = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2
        }
        
        # Save model
        safe_name = name.replace(" ", "_").lower()
        joblib.dump(model, f'models/{safe_name}_model.pkl')
        
        print(f"  {name} - R²: {r2:.4f}")
    
    # Save other components
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_columns, 'models/feature_columns.pkl')
    joblib.dump({
        'brands': sorted(df['brand'].unique()),
        'fuel_types': sorted(df['fuel_type'].unique()),
        'transmissions': sorted(df['transmission'].unique())
    }, 'models/categorical_mappings.pkl')
    joblib.dump(model_metrics, 'models/model_metrics.pkl')
    
    print(f"\n✅ All models saved successfully!")
    print(f"📁 Models location: {os.path.abspath('models')}")

if __name__ == "__main__":
    main()