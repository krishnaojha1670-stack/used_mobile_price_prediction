from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)
@app.route('/')
def home():
    return "Welcome to the Used Smartphones Price Prediction API!"

model = pickle.load(open('model/model.pkl', 'rb'))
columns = pickle.load(open('model/columns.pkl', 'rb'))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])


# same encoding as training 

    df = pd.get_dummies(df) 
    df = df.reindex(columns=columns, fill_value=0)


    pred = model.predict(df)[0]

    return jsonify({"predicted_price": int(pred)})

if __name__ == "__main__":
    app.run()