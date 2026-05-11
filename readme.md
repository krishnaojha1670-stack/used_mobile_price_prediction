#  Used Smartphones Price Prediction (ML + Flask API)

## Install

pip install -r requirements.txt

## Run Model Training

python model_training.py

## Run API

python app.py

## API Endpoint

POST /predict

## Example Request

{
"original_price": 50000,
"years_used": 2,
"battery_health": 85,
"screen_condition": 4,
"body_condition": 4,
"storage_gb": 128,
"ram_gb": 6,
"repair_history": 1,
"usage_intensity": "medium",
"brand": "Samsung",
"model_tier": "mid",
"has_warranty": "yes"
}

## Example Response

{
"predicted_price": 30873
}
