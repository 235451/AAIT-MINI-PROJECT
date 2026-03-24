# src/predict.py
"""
Diabetes Prediction Script for UI Integration
This script provides functions to predict diabetes risk based on patient data
"""

import joblib
import numpy as np
import pandas as pd

class DiabetesPredictor:
    """
    Diabetes Prediction Model Wrapper
    Handles input validation, prediction, and output formatting
    """
    
    def __init__(self, model_path='outputs/diabetes_prediction_model.pkl', 
                 scaler_path='outputs/scaler.pkl'):
        """
        Initialize the predictor with trained model and scaler
        
        Args:
            model_path: Path to the saved model file
            scaler_path: Path to the saved scaler file
        """
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 
                              'SkinThickness', 'Insulin', 'BMI', 
                              'DiabetesPedigreeFunction', 'Age']
        
    def validate_input(self, patient_data):
        """
        Validate input data
        
        Args:
            patient_data: Dictionary containing patient measurements
            
        Returns:
            Tuple (is_valid, error_message)
        """
        # Check for missing fields
        missing_fields = [field for field in self.feature_names if field not in patient_data]
        if missing_fields:
            return False, f"Missing fields: {missing_fields}"
        
        # Validate ranges (medical reference ranges)
        validation_rules = {
            'Pregnancies': (0, 20, "Number of pregnancies should be between 0 and 20"),
            'Glucose': (0, 300, "Glucose level should be between 0 and 300 mg/dL"),
            'BloodPressure': (0, 200, "Blood pressure should be between 0 and 200 mm Hg"),
            'SkinThickness': (0, 100, "Skin thickness should be between 0 and 100 mm"),
            'Insulin': (0, 900, "Insulin level should be between 0 and 900 µU/mL"),
            'BMI': (0, 70, "BMI should be between 0 and 70 kg/m²"),
            'DiabetesPedigreeFunction': (0, 2.5, "Diabetes pedigree function should be between 0 and 2.5"),
            'Age': (0, 120, "Age should be between 0 and 120 years")
        }
        
        for field, (min_val, max_val, message) in validation_rules.items():
            value = patient_data.get(field, 0)
            if value < min_val or value > max_val:
                return False, f"Invalid {field}: {message}"
        
        return True, "Valid input"
    
    def predict(self, patient_data):
        """
        Predict diabetes risk for a patient
        
        Args:
            patient_data: Dictionary containing patient measurements
            
        Returns:
            Dictionary with prediction results
        """
        # Validate input
        is_valid, message = self.validate_input(patient_data)
        if not is_valid:
            return {
                'success': False,
                'error': message,
                'prediction': None,
                'probability': None,
                'risk_level': None
            }
        
        # Prepare feature vector in correct order
        features = [patient_data[field] for field in self.feature_names]
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features_array)
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        
        # Get probability
        if hasattr(self.model, 'predict_proba'):
            probability = self.model.predict_proba(features_scaled)[0][1]
        else:
            # For models without predict_proba (like SVM)
            probability = prediction  # Fallback
        
        # Determine risk level
        if probability >= 0.7:
            risk_level = "High Risk"
        elif probability >= 0.3:
            risk_level = "Moderate Risk"
        else:
            risk_level = "Low Risk"
        
        # Prepare result
        result = {
            'success': True,
            'error': None,
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_level': risk_level,
            'message': self._get_advice(prediction, probability, patient_data)
        }
        
        return result
    
    def _get_advice(self, prediction, probability, patient_data):
        """
        Generate personalized advice based on prediction
        
        Args:
            prediction: 0 or 1
            probability: Probability score
            patient_data: Patient measurements
            
        Returns:
            String with advice
        """
        if prediction == 1:
            return (f"⚠️ HIGH RISK: Your probability of diabetes is {probability*100:.1f}%. "
                   f"Please consult a healthcare provider immediately. "
                   f"Consider lifestyle changes including regular exercise and healthy diet.")
        else:
            return (f"✓ LOW RISK: Your probability of diabetes is {probability*100:.1f}%. "
                   f"Maintain a healthy lifestyle with balanced diet and regular exercise. "
                   f"Annual check-ups are recommended for prevention.")
    
    def predict_batch(self, patient_data_list):
        """
        Predict for multiple patients
        
        Args:
            patient_data_list: List of patient dictionaries
            
        Returns:
            List of prediction results
        """
        results = []
        for patient_data in patient_data_list:
            results.append(self.predict(patient_data))
        return results


# Example usage for UI integration
def main():
    """
    Example usage of the predictor
    """
    # Initialize predictor
    predictor = DiabetesPredictor()
    
    # Example patient data (should match UI input fields)
    patient = {
        'Pregnancies': 2,
        'Glucose': 148,
        'BloodPressure': 72,
        'SkinThickness': 35,
        'Insulin': 0,
        'BMI': 33.6,
        'DiabetesPedigreeFunction': 0.627,
        'Age': 50
    }
    
    # Make prediction
    result = predictor.predict(patient)
    
    print("=" * 50)
    print("DIABETES RISK PREDICTION")
    print("=" * 50)
    print(f"Prediction: {'Diabetic' if result['prediction'] == 1 else 'Non-Diabetic'}")
    print(f"Probability: {result['probability']*100:.2f}%")
    print(f"Risk Level: {result['risk_level']}")
    print(f"\nAdvice: {result['message']}")
    print("=" * 50)

if __name__ == "__main__":
    main()