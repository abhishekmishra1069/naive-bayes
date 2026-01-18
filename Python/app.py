"""
Naive Bayes Classification Web Application
This application provides a Flask web interface for making predictions using a Gaussian Naive Bayes classifier.
It demonstrates the application of the Naive Bayes algorithm to classify social network ad interactions.
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score
import json

# Initialize Flask application
app = Flask(__name__)

# Global variables to store model and scaler
classifier = None
scaler = None
model_accuracy = None

def train_model():
    """
    Train the Naive Bayes classifier on the Social Network Ads dataset.
    Returns: Trained classifier, scaler, and accuracy score
    """
    global classifier, scaler, model_accuracy
    
    try:
        # Load the dataset
        dataset = pd.read_csv('Social_Network_Ads.csv')
        
        # Extract features and target variable
        X = dataset.iloc[:, :-1].values
        y = dataset.iloc[:, -1].values
        
        # Split dataset into training (75%) and testing (25%) sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
        
        # Initialize and fit the scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Initialize and train the Naive Bayes classifier
        classifier = GaussianNB()
        classifier.fit(X_train_scaled, y_train)
        
        # Calculate model accuracy on test set
        y_pred = classifier.predict(X_test_scaled)
        model_accuracy = accuracy_score(y_test, y_pred)
        
        return True
    except Exception as e:
        print(f"Error training model: {e}")
        return False

@app.route('/')
def index():
    """
    Serve the home page with model information.
    """
    return render_template('index.html', accuracy=model_accuracy)

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    API endpoint to make predictions for new samples.
    Expected JSON input: {"age": int, "estimated_salary": float}
    Returns: JSON with prediction (0 or 1) and probability
    """
    try:
        # Parse incoming JSON data
        data = request.get_json()
        age = float(data['age'])
        salary = float(data['salary'])
        
        # Validate input ranges
        if age < 0 or age > 150:
            return jsonify({'error': 'Age must be between 0 and 150'}), 400
        if salary < 0:
            return jsonify({'error': 'Salary must be positive'}), 400
        
        # Scale the input data using the trained scaler
        sample = np.array([[age, salary]])
        sample_scaled = scaler.transform(sample)
        
        # Make prediction
        prediction = classifier.predict(sample_scaled)[0]
        
        # Get prediction probabilities for both classes
        probabilities = classifier.predict_proba(sample_scaled)[0]
        
        # Return results as JSON
        return jsonify({
            'prediction': int(prediction),
            'probability_class_0': float(probabilities[0]),
            'probability_class_1': float(probabilities[1]),
            'interpretation': 'Will NOT purchase ad' if prediction == 0 else 'Will purchase ad'
        })
    
    except KeyError:
        return jsonify({'error': 'Missing required fields: age, salary'}), 400
    except ValueError as e:
        return jsonify({'error': f'Invalid input values: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """
    API endpoint to retrieve model information.
    Returns: JSON with model accuracy and feature information
    """
    return jsonify({
        'accuracy': float(model_accuracy) if model_accuracy else None,
        'features': ['Age', 'Estimated Salary'],
        'algorithm': 'Gaussian Naive Bayes',
        'classes': ['No Purchase', 'Purchase']
    })

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Train the model on startup
    if train_model():
        print("Model trained successfully!")
        print(f"Model Accuracy: {model_accuracy:.4f}")
        # Start Flask development server
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to train model. Exiting.")
        exit(1)
