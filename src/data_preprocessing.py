# src/data_preprocessing.py
"""
Data Preprocessing Module for Diabetes Dataset
Handles data cleaning, transformation, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DiabetesDataPreprocessor:
    """
    Data preprocessing class for diabetes prediction
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def clean_data(self, df):
        """
        Clean the dataset by handling missing values
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Create a copy
        df_clean = df.copy()
        
        # Columns that should not have zeros in medical context
        medical_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        
        # Replace zeros with NaN
        for col in medical_cols:
            df_clean[col] = df_clean[col].replace(0, np.nan)
        
        # Impute missing values with median
        for col in medical_cols:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
        
        return df_clean
    
    def feature_engineering(self, df):
        """
        Create new features from existing ones
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            DataFrame with additional features
        """
        df_fe = df.copy()
        
        # BMI Category
        def bmi_category(bmi):
            if bmi < 18.5:
                return 'Underweight'
            elif bmi < 25:
                return 'Normal'
            elif bmi < 30:
                return 'Overweight'
            else:
                return 'Obese'
        
        df_fe['BMI_Category'] = df_fe['BMI'].apply(bmi_category)
        
        # Age Group
        def age_group(age):
            if age < 30:
                return 'Young'
            elif age < 50:
                return 'Middle'
            else:
                return 'Senior'
        
        df_fe['Age_Group'] = df_fe['Age'].apply(age_group)
        
        # Glucose Category
        def glucose_category(glucose):
            if glucose < 100:
                return 'Normal'
            elif glucose < 126:
                return 'Prediabetes'
            else:
                return 'Diabetes'
        
        df_fe['Glucose_Category'] = df_fe['Glucose'].apply(glucose_category)
        
        # Create interaction features
        df_fe['Glucose_BMI_Ratio'] = df_fe['Glucose'] / (df_fe['BMI'] + 1)
        df_fe['Age_Pregnancies_Interaction'] = df_fe['Age'] * (df_fe['Pregnancies'] + 1)
        
        return df_fe
    
    def prepare_features(self, df, feature_columns, target_column='Outcome'):
        """
        Prepare features and target for modeling
        
        Args:
            df: Processed DataFrame
            feature_columns: List of features to use
            target_column: Name of target column
            
        Returns:
            X (features), y (target)
        """
        X = df[feature_columns]
        y = df[target_column] if target_column in df.columns else None
        
        return X, y
    
    def scale_features(self, X_train, X_test=None):
        """
        Scale features using StandardScaler
        
        Args:
            X_train: Training features
            X_test: Testing features (optional)
            
        Returns:
            Scaled features
        """
        if not self.is_fitted:
            X_train_scaled = self.scaler.fit_transform(X_train)
            self.is_fitted = True
        else:
            X_train_scaled = self.scaler.transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def get_feature_columns(self, include_categorical=True):
        """
        Get the default feature columns for modeling
        
        Args:
            include_categorical: Whether to include engineered categorical features
            
        Returns:
            List of feature column names
        """
        base_features = ['Pregnancies', 'Glucose', 'BloodPressure', 
                        'SkinThickness', 'Insulin', 'BMI', 
                        'DiabetesPedigreeFunction', 'Age']
        
        if include_categorical:
            # For numerical encoding, we'll handle categorical features separately
            # This function returns base features; categorical ones will be one-hot encoded
            return base_features
        
        return base_features


# Example usage
if __name__ == "__main__":
    # Load data
    df = pd.read_csv('data/diabetesdataset-medicalrecords.csv')
    
    # Initialize preprocessor
    preprocessor = DiabetesDataPreprocessor()
    
    # Clean data
    df_clean = preprocessor.clean_data(df)
    print(f"Data cleaned. Shape: {df_clean.shape}")
    
    # Feature engineering
    df_fe = preprocessor.feature_engineering(df_clean)
    print(f"Features engineered. New columns: {[col for col in df_fe.columns if col not in df_clean.columns]}")
    
    print("\nPreprocessing completed successfully!")