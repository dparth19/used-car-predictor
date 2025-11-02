# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-result {
        background-color: #d4edda;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        border: 2px solid #28a745;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

class CarPricePredictorUI:
    def __init__(self):
        self.models = {}
        self.scaler = None
        self.feature_columns = None
        self.categorical_mappings = None
        self.model_metrics = None
        self.loaded = False
    
    @st.cache_resource
    def load_models(_self):
        """Load pre-trained models and metadata with caching"""
        try:
            # Model files mapping
            model_files = {
                'Linear Regression': 'linear_regression_model.pkl',
                'Decision Tree': 'decision_tree_model.pkl',
                'Random Forest': 'random_forest_model.pkl',
                'SVM': 'svm_model.pkl',
                'KNN': 'knn_model.pkl',
                'Neural Network': 'neural_network_model.pkl'
            }
            
            loaded_models = {}
            
            for name, file in model_files.items():
                try:
                    model_path = f'models/{file}'
                    if os.path.exists(model_path):
                        model = joblib.load(model_path)
                        loaded_models[name] = {
                            'model': model,
                            'use_scaled': name in ['SVM', 'KNN', 'Neural Network']
                        }
                    else:
                        st.warning(f"Model file not found: {model_path}")
                except Exception as e:
                    st.warning(f"Error loading {name}: {str(e)}")
            
            # Load other components
            scaler = joblib.load('models/scaler.pkl')
            feature_columns = joblib.load('models/feature_columns.pkl')
            categorical_mappings = joblib.load('models/categorical_mappings.pkl')
            model_metrics = joblib.load('models/model_metrics.pkl')
            
            return {
                'models': loaded_models,
                'scaler': scaler,
                'feature_columns': feature_columns,
                'categorical_mappings': categorical_mappings,
                'model_metrics': model_metrics,
                'loaded': True
            }
            
        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            st.info("Please make sure all model files are in the 'models' folder")
            return {
                'models': {},
                'scaler': None,
                'feature_columns': None,
                'categorical_mappings': None,
                'model_metrics': None,
                'loaded': False
            }

def main():
    # Header
    st.markdown('<h1 class="main-header">🚗 Used Car Price Predictor</h1>', unsafe_allow_html=True)
    
    # Initialize UI
    predictor_ui = CarPricePredictorUI()
    
    # Load models with caching
    with st.spinner("Loading pre-trained models..."):
        model_data = predictor_ui.load_models()
    
    if not model_data['loaded']:
        st.error("""
        ## Models not loaded!
        
        Please make sure:
        1. All model files are in the 'models' folder
        2. Required files exist:
           - linear_regression_model.pkl
           - decision_tree_model.pkl  
           - random_forest_model.pkl
           - svm_model.pkl
           - knn_model.pkl
           - neural_network_model.pkl
           - scaler.pkl
           - feature_columns.pkl
           - categorical_mappings.pkl
           - model_metrics.pkl
        """)
        return
    
    # Assign loaded data
    predictor_ui.models = model_data['models']
    predictor_ui.scaler = model_data['scaler']
    predictor_ui.feature_columns = model_data['feature_columns']
    predictor_ui.categorical_mappings = model_data['categorical_mappings']
    predictor_ui.model_metrics = model_data['model_metrics']
    predictor_ui.loaded = True
    
    # Sidebar
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Choose Section", 
                                   ["🏠 Price Prediction", "📊 Model Performance", "ℹ️ About"])
    
    if app_mode == "🏠 Price Prediction":
        show_price_prediction(predictor_ui)
    elif app_mode == "📊 Model Performance":
        show_model_performance(predictor_ui)
    elif app_mode == "ℹ️ About":
        show_about_section(predictor_ui)

def show_price_prediction(predictor_ui):
    st.header("💰 Car Price Prediction")
    
    st.info("""
    Enter the details of the car below to get price predictions from multiple machine learning models.
    All models were pre-trained on a comprehensive dataset of used cars.
    """)
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        brand = st.selectbox("Brand", predictor_ui.categorical_mappings['brands'])
        model_year = st.slider("Model Year", 1990, 2024, 2020)
        mileage = st.number_input("Mileage", min_value=0, max_value=500000, value=50000, step=1000)
        fuel_type = st.selectbox("Fuel Type", predictor_ui.categorical_mappings['fuel_types'])
    
    with col2:
        transmission = st.selectbox("Transmission", predictor_ui.categorical_mappings['transmissions'])
        engine_power = st.number_input("Engine Power (HP)", min_value=50, max_value=1000, value=200, step=10)
        has_accident = st.selectbox("Has Accident History", ["No", "Yes"])
        clean_title = st.selectbox("Clean Title", ["Yes", "No"])
    
    if st.button("Predict Price", type="primary", use_container_width=True):
        # Prepare input data
        input_data = {
            'brand': brand,
            'model_year': model_year,
            'milage': mileage,
            'fuel_type': fuel_type,
            'transmission': transmission,
            'car_age': 2024 - model_year,
            'has_accident': 1 if has_accident == "Yes" else 0,
            'has_clean_title': 1 if clean_title == "Yes" else 0,
            'engine_power': engine_power
        }
        
        # Get predictions
        predictions = predict_price(predictor_ui, input_data)
        
        if predictions:
            display_prediction_results(predictions, input_data)

def predict_price(predictor_ui, input_data):
    """Predict price using all loaded models"""
    # Create input DataFrame
    input_df = pd.DataFrame([input_data])
    
    # One-hot encode categorical variables
    categorical_cols = ['brand', 'fuel_type', 'transmission']
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
    
    # Ensure all columns match training data
    for col in predictor_ui.feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    
    # Reorder columns to match training data
    input_encoded = input_encoded[predictor_ui.feature_columns]
    
    # Get predictions from all models
    predictions = {}
    for name, model_info in predictor_ui.models.items():
        try:
            if model_info['use_scaled']:
                input_scaled = predictor_ui.scaler.transform(input_encoded)
                pred = model_info['model'].predict(input_scaled)[0]
            else:
                pred = model_info['model'].predict(input_encoded)[0]
            
            predictions[name] = max(0, pred)  # Ensure non-negative price
        except Exception as e:
            st.warning(f"Prediction failed for {name}: {str(e)}")
    
    return predictions

def display_prediction_results(predictions, input_data):
    """Display prediction results in an organized way"""
    st.markdown("---")
    st.markdown('<div class="prediction-result">', unsafe_allow_html=True)
    st.subheader("🎯 Prediction Results")
    
    # Create results table
    results_data = []
    for model, price in predictions.items():
        results_data.append({
            'Model': model,
            'Predicted Price': f"${price:,.2f}"
        })
    
    results_df = pd.DataFrame(results_data)
    
    # Display results
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.dataframe(results_df, width='stretch', hide_index=True)
    
    with col2:
        avg_price = np.mean(list(predictions.values()))
        st.metric("Average Predicted Price", f"${avg_price:,.2f}")
        
        min_price = min(predictions.values())
        max_price = max(predictions.values())
        st.metric("Price Range", f"${min_price:,.0f} - ${max_price:,.0f}")
    
    # Visualization
    st.subheader("📊 Model Predictions Comparison")
    
    fig = go.Figure()
    models = list(predictions.keys())
    prices = list(predictions.values())
    
    fig.add_trace(go.Bar(
        x=models,
        y=prices,
        marker_color=['#1f77b4' if 'Forest' in model else '#ff7f0e' for model in models],
        text=[f"${price:,.0f}" for price in prices],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Price Predictions by Model",
        xaxis_title="Model",
        yaxis_title="Predicted Price ($)",
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def show_model_performance(predictor_ui):
    st.header("📊 Model Performance")
    
    st.info("""
    Below are the performance metrics for all pre-trained models.
    These metrics were calculated on the test dataset during training.
    """)
    
    if predictor_ui.model_metrics:
        # Create metrics table
        metrics_data = []
        for model_name, metrics in predictor_ui.model_metrics.items():
            metrics_data.append({
                'Model': model_name,
                'R² Score': f"{metrics['R2']:.4f}",
                'MAE': f"${metrics['MAE']:,.2f}",
                'RMSE': f"${metrics['RMSE']:,.2f}"
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, width='stretch', hide_index=True)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # R² Scores
            models = list(predictor_ui.model_metrics.keys())
            r2_scores = [predictor_ui.model_metrics[model]['R2'] for model in models]
            
            fig1 = px.bar(
                x=models, y=r2_scores,
                title="R² Scores by Model (Higher is Better)",
                labels={'x': 'Model', 'y': 'R² Score'},
                color=r2_scores,
                color_continuous_scale='Viridis'
            )
            fig1.update_layout(showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # RMSE Comparison
            rmse_scores = [predictor_ui.model_metrics[model]['RMSE'] for model in models]
            
            fig2 = px.bar(
                x=models, y=rmse_scores,
                title="RMSE by Model (Lower is Better)",
                labels={'x': 'Model', 'y': 'RMSE ($)'},
                color=rmse_scores,
                color_continuous_scale='Reds_r'
            )
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)
        
        # Best model info
        best_model = max(predictor_ui.model_metrics.items(), key=lambda x: x[1]['R2'])
        st.success(f"**Best Performing Model**: {best_model[0]} (R²: {best_model[1]['R2']:.4f})")

def show_about_section(predictor_ui):
    st.header("ℹ️ About This Application")
    
    st.markdown("""
    ## Used Car Price Prediction System
    
    This application uses machine learning to predict used car prices based on various features.
    
    ### 🚀 Features
    - **6 Different ML Models**: Linear Regression, Decision Tree, Random Forest, SVM, KNN, Neural Network
    - **Real-time Predictions**: Get instant price estimates
    - **Model Comparison**: Compare predictions from multiple algorithms
    - **Performance Metrics**: View model accuracy and error metrics
    
    ### 🤖 Machine Learning Models
    The following algorithms are implemented:
    
    1. **Linear Regression** - Baseline model
    2. **Decision Tree** - Non-linear relationships
    3. **Random Forest** - Ensemble method
    4. **SVM** - Support Vector Machine for regression
    5. **KNN** - K-Nearest Neighbors
    6. **Neural Network** - Multi-layer perceptron with backpropagation
    
    ### 📊 Evaluation Metrics
    - **R² Score**: Coefficient of determination
    - **MAE**: Mean Absolute Error
    - **RMSE**: Root Mean Squared Error
    
    ### 🛠️ Technical Implementation
    - **Backend**: Models trained using scikit-learn
    - **Frontend**: Streamlit web application
    - **Deployment**: Streamlit Cloud
    """)
    
    if predictor_ui.loaded:
        st.success("✅ Models successfully loaded and ready for predictions!")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Number of Models", len(predictor_ui.models))
        with col2:
            st.metric("Number of Features", len(predictor_ui.feature_columns))
        with col3:
            st.metric("Status", "Ready 🟢")

if __name__ == "__main__":
    main()