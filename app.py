import numpy as np
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# โหลดโมเดล
with open('iris_model.pkl', 'rb') as f:
    model = pickle.load(f)
iris_target_names = ['setosa', 'versicolor', 'virginica']

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    try:
        features = np.array(data['features'])
        if features.ndim == 1:
            features = features.reshape(1, -1)
        prediction_index = model.predict(features)
        predicted_class = iris_target_names[prediction_index[0]]
        return jsonify({
            'input_features': data['features'],
            'predicted_class': predicted_class
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/', methods=['GET'])
def home():
    return "<h1>Iris Prediction API</h1>"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)