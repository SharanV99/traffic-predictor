from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import joblib
import pandas as pd
import numpy as np
from model_utils import TrafficLSTM
import os

app = FastAPI(title="Metro Traffic Volume Predictor", description="LSTM Model for forecasting I-94 Traffic")

# Load Artifacts
try:
    scaler = joblib.load('scaler.pkl')
    # input_size=17 matches your Colab training features
    model = TrafficLSTM(input_size=17, hidden_size=50, output_size=1)
    model.load_state_dict(torch.load('traffic_model.pth', map_location=torch.device('cpu')))
    model.eval()
    print("Model and Scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model/scaler: {e}")
    model = None
    scaler = None

class TrafficInput(BaseModel):
    holiday: str  # "None", "Christmas", etc.
    temp: float
    rain_1h: float
    snow_1h: float
    clouds_all: int
    weather_main: str # "Clouds", "Clear", "Rain", etc.
    hour: int
    month: int

def preprocess_input(data: TrafficInput):
    input_dict = data.dict()
    df = pd.DataFrame([input_dict])
    
    # 1. Handle Holiday
    df['is_holiday'] = df['holiday'].apply(lambda x: 0 if x == 'None' else 1)
    
    # 2. Setup Columns for One-Hot Encoding (matching training order)
    expected_cols = ['traffic_volume', 'rain_1h', 'snow_1h', 'clouds_all', 'is_holiday', 'hour', 'month', 
                     'weather_main_Clouds', 'weather_main_Drizzle', 'weather_main_Fog', 
                     'weather_main_Haze', 'weather_main_Mist', 'weather_main_Rain', 
                     'weather_main_Smoke', 'weather_main_Snow', 'weather_main_Squall', 
                     'weather_main_Thunderstorm']
    
    processed_df = pd.DataFrame(0, index=[0], columns=expected_cols)
    
    # 3. Fill Numerical Data
    processed_df['rain_1h'] = df['rain_1h']
    processed_df['snow_1h'] = df['snow_1h']
    processed_df['clouds_all'] = df['clouds_all']
    processed_df['is_holiday'] = df['is_holiday']
    processed_df['hour'] = df['hour']
    processed_df['month'] = df['month']
    
    # 4. Handle Weather Category
    weather_col = f"weather_main_{data.weather_main}"
    if weather_col in processed_df.columns:
        processed_df[weather_col] = 1
        
    # Dummy target for scaling
    processed_df['traffic_volume'] = 0
    
    # Reorder to match training
    processed_df = processed_df[expected_cols]
    
    # Scale
    scaled_data = scaler.transform(processed_df.values)
    return scaled_data

@app.post("/predict")
def predict_traffic(input_data: TrafficInput):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        scaled_features = preprocess_input(input_data)
        
        # Fake a sequence (Batch=1, Seq=24, Features=17)
        seq_data = np.tile(scaled_features, (24, 1))
        input_tensor = torch.from_numpy(seq_data).float().unsqueeze(0)
        
        with torch.no_grad():
            prediction = model(input_tensor)
            
        # Inverse Scale to get real traffic number
        pred_value = prediction.item()
        dummy_row = np.zeros((1, 17))
        dummy_row[0, 0] = pred_value
        real_prediction = scaler.inverse_transform(dummy_row)[0, 0]
        
        return {"predicted_traffic_volume": round(real_prediction, 2)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def home():
    return {"message": "Traffic API Running. Visit /docs to test."}