# train_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.df = None
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.label_encoders = {}
    
    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing data...")
        
        # Load data
        self.df = pd.read_csv('used_cars.csv')
        
        # Data cleaning
        self.df['price'] = self.df['price'].replace('[\$,]', '', regex=True).astype(float)
        self.df['milage'] = self.df['milage'].str.replace(' mi.', '').str.replace(',', '').astype(float)
        
        # Handle missing values
        self.df['fuel_type'].fillna('Unknown', inplace=True)
        self.df['clean_title'].fillna('No', inplace=True)
        self.df['int_col'].fillna('Unknown', inplace=True)
        self.df['ext_col'].fillna('Unknown', inplace=True)
        
        # Feature engineering
        self.df['car_age'] = 2024 - self.df['model_year']
        self.df['has_accident'] = self.df['accident'].apply(lambda x: 1 if 'accident' in str(x).lower() else 0)
        self.df['has_clean_title'] = self.df['clean_title'].apply(lambda x: 1 if str(x).lower() == 'yes' else 0)
        
        # Extract engine power
        def extract_engine_power(engine_str):
            if isinstance(engine_str, str) and 'HP' in engine_str:
                try:
                    return float(engine_str.split('HP')[0].strip())
                except:
                    return None
            return None
        
        self.df['engine_power'] = self.df['engine'].apply(extract_engine_power)
        self.df['engine_power'].fillna(self.df['engine_power'].median(), inplace=True)
        
        print(f"Dataset loaded with {len(self.df)} records")
    
    def prepare_features(self):
        """Prepare features for modeling"""
        print("Preparing features...")
        
        features = ['brand', 'model_year', 'milage', 'fuel_type', 'transmission', 
                   'car_age', 'has_accident', 'has_clean_title', 'engine_power']
        
        X = self.df[features]
        y = self.df['price']
        
        # One-hot encoding
        categorical_cols = ['brand', 'fuel_type', 'transmission']
        X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        self.feature_columns = X_encoded.columns.tolist()
        
        # Save categorical mappings for UI
        self.categorical_mappings = {
            'brands': sorted(self.df['brand'].unique()),
            'fuel_types': sorted(self.df['fuel_type'].unique()),
            'transmissions': sorted(self.df['transmission'].unique())
        }
        
        return X_encoded, y
    
    def train_all_models(self):
        """Train all machine learning models"""
        X, y = self.prepare_features()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models with configurations
        model_configs = {
            'Linear Regression': {
                'model': LinearRegression(),
                'use_scaled': False,
                'params': {}
            },
            'Decision Tree': {
                'model': DecisionTreeRegressor(random_state=42),
                'use_scaled': False,
                'params': {'max_depth': 20, 'min_samples_split': 10}
            },
            'Random Forest': {
                'model': RandomForestRegressor(random_state=42),
                'use_scaled': False,
                'params': {'n_estimators': 200, 'max_depth': 20, 'min_samples_split': 5}
            },
            'SVM': {
                'model': SVR(),
                'use_scaled': True,
                'params': {'kernel': 'rbf', 'C': 1.0}
            },
            'KNN': {
                'model': KNeighborsRegressor(),
                'use_scaled': True,
                'params': {'n_neighbors': 5}
            },
            'Neural Network': {
                'model': MLPRegressor(random_state=42),
                'use_scaled': True,
                'params': {'hidden_layer_sizes': (100, 50), 'max_iter': 1000, 'early_stopping': True}
            }
        }
        
        results = {}
        
        for name, config in model_configs.items():
            print(f"Training {name}...")
            
            # Set parameters
            model = config['model']
            model.set_params(**config['params'])
            
            if config['use_scaled']:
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
            
            results[name] = {
                'model': model,
                'metrics': {
                    'MAE': mae,
                    'MSE': mse,
                    'RMSE': rmse,
                    'R2': r2
                },
                'use_scaled': config['use_scaled']
            }
            
            self.models[name] = results[name]
            
            print(f"  {name} - R²: {r2:.4f}, RMSE: ${rmse:,.2f}")
        
        return results, X_test, y_test
    
    def hyperparameter_tuning(self):
        """Perform hyperparameter tuning for Random Forest"""
        print("Performing hyperparameter tuning for Random Forest...")
        
        X, y = self.prepare_features()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Use a smaller parameter grid for faster training
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20],
            'min_samples_split': [2, 5]
        }
        
        rf = RandomForestRegressor(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        
        # Calculate metrics for the best model
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best R² score: {r2:.4f}")
        
        return best_model, {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2
        }
    
    def save_models(self):
        """Save all trained models and metadata"""
        print("Saving models and metadata...")
        
        # Save individual models
        for name, model_info in self.models.items():
            # Create safe filename
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
            joblib.dump(model_info['model'], f'models/{safe_name}_model.pkl')
        
        # Save scaler
        joblib.dump(self.scaler, 'models/scaler.pkl')
        
        # Save feature columns
        joblib.dump(self.feature_columns, 'models/feature_columns.pkl')
        
        # Save categorical mappings
        joblib.dump(self.categorical_mappings, 'models/categorical_mappings.pkl')
        
        # Save model metrics (only for models that have full metrics)
        metrics = {}
        for name, info in self.models.items():
            if 'metrics' in info and isinstance(info['metrics'], dict):
                metrics[name] = info['metrics']
        
        joblib.dump(metrics, 'models/model_metrics.pkl')
        
        print("All models and metadata saved successfully!")
    
    def print_model_summary(self):
        """Print summary of all models"""
        print("\n" + "="*50)
        print("MODEL TRAINING SUMMARY")
        print("="*50)
        
        for name, info in self.models.items():
            if 'metrics' in info and isinstance(info['metrics'], dict):
                metrics = info['metrics']
                print(f"\n{name}:")
                print(f"  R² Score: {metrics.get('R2', 'N/A'):.4f}")
                print(f"  MAE: ${metrics.get('MAE', 'N/A'):,.2f}")
                print(f"  RMSE: ${metrics.get('RMSE', 'N/A'):,.2f}")
            else:
                print(f"\n{name}: Metrics not available")

def main():
    # Create models directory
    import os
    os.makedirs('models', exist_ok=True)
    
    # Initialize and train models
    trainer = ModelTrainer()
    
    # Load and preprocess data
    trainer.load_and_preprocess_data()
    
    # Train all models
    print("\n" + "="*50)
    print("TRAINING BASE MODELS")
    print("="*50)
    results, X_test, y_test = trainer.train_all_models()
    
    # Perform hyperparameter tuning
    print("\n" + "="*50)
    print("HYPERPARAMETER TUNING")
    print("="*50)
    best_rf, best_metrics = trainer.hyperparameter_tuning()
    trainer.models['Random Forest Tuned'] = {
        'model': best_rf,
        'metrics': best_metrics,
        'use_scaled': False
    }
    
    # Print summary
    trainer.print_model_summary()
    
    # Save all models
    print("\n" + "="*50)
    print("SAVING MODELS")
    print("="*50)
    trainer.save_models()
    
    print("\n🎉 Training completed! Models are ready for the Streamlit UI.")
    print(f"📁 Models saved in: {os.path.abspath('models')}")

if __name__ == "__main__":
    main()