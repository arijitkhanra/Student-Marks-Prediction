from flask import Flask, request, render_template, jsonify
import pickle

app = Flask(__name__)

# Load the trained model
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Warning: model.pkl not found. Make sure to run train_model.py first.")
    model = None

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    if request.method == 'POST':
        try:
            # Get study hours from form
            hours = float(request.form['hours'])
            
            # Make prediction
            if model:
                # model is a dictionary with 'm' (slope) and 'c' (intercept)
                pred_marks = model['m'] * hours + model['c']
                
                # Clip the prediction to be within reasonable bounds (0-100)
                pred_marks = max(0, min(100, pred_marks))
                prediction = round(pred_marks, 2)
            else:
                prediction = "Error: Model not trained"
        except Exception as e:
            prediction = f"Error: {str(e)}"
            
    return render_template('index.html', prediction=prediction)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    data = request.get_json()
    if 'hours' not in data:
        return jsonify({'error': 'Missing hours parameter'}), 400
        
    try:
        hours = float(data['hours'])
        if model:
            pred_marks = model['m'] * hours + model['c']
            pred_marks = max(0, min(100, pred_marks))
            return jsonify({
                'hours': hours,
                'predicted_marks': round(pred_marks, 2)
            })
        else:
            return jsonify({'error': 'Model not trained'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
