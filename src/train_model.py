# src/train_model.py
"""
Model Training Module for Diabetes Prediction
Trains multiple models and saves the best one for production use
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys
from datetime import datetime

# Add parent directory to path if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns

# Import custom preprocessor
from data_preprocessing import DiabetesDataPreprocessor


class DiabetesModelTrainer:
    """
    Model training and evaluation class for diabetes prediction
    """
    
    def __init__(self, data_path, output_dir='outputs'):
        """
        Initialize trainer with data path
        
        Args:
            data_path: Path to the CSV dataset
            output_dir: Directory to save outputs
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.preprocessor = DiabetesDataPreprocessor()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
    def load_and_prepare_data(self):
        """
        Load data and prepare for modeling
        """
        print("=" * 60)
        print("STEP 1: LOADING AND PREPARING DATA")
        print("=" * 60)
        
        # Load data
        self.df = pd.read_csv(self.data_path)
        print(f"✓ Data loaded successfully")
        print(f"  - Shape: {self.df.shape}")
        print(f"  - Columns: {list(self.df.columns)}")
        
        # Clean data
        print("\n✓ Cleaning data...")
        self.df_clean = self.preprocessor.clean_data(self.df)
        
        # Feature engineering
        print("\n✓ Creating engineered features...")
        self.df_fe = self.preprocessor.feature_engineering(self.df_clean)
        
        # Prepare features for modeling (base features only, categorical will be one-hot encoded)
        base_features = self.preprocessor.get_feature_columns(include_categorical=False)
        
        # One-hot encode categorical features
        categorical_features = ['BMI_Category', 'Age_Group', 'Glucose_Category']
        self.df_encoded = pd.get_dummies(self.df_fe, columns=categorical_features, drop_first=True)
        
        # Prepare X and y
        feature_cols = base_features + [col for col in self.df_encoded.columns 
                                        if any(cat in col for cat in categorical_features)]
        
        self.X = self.df_encoded[feature_cols]
        self.y = self.df_encoded['Outcome']
        
        print(f"\n✓ Features prepared:")
        print(f"  - Number of features: {self.X.shape[1]}")
        print(f"  - Features: {feature_cols}")
        print(f"  - Target distribution:\n    {self.y.value_counts().to_dict()}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        print(f"\n✓ Data split:")
        print(f"  - Training set: {self.X_train.shape[0]} samples")
        print(f"  - Testing set: {self.X_test.shape[0]} samples")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        print(f"\n✓ Features scaled using StandardScaler")
        
        return True
    
    def define_models(self):
        """
        Define all models to train
        """
        print("\n" + "=" * 60)
        print("STEP 2: DEFINING MODELS")
        print("=" * 60)
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                random_state=42, 
                n_estimators=100,
                max_depth=10,
                class_weight='balanced'
            ),
            'SVM': SVC(
                random_state=42, 
                probability=True,
                class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                random_state=42,
                n_estimators=100,
                learning_rate=0.1
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance'
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=42,
                max_depth=5,
                class_weight='balanced'
            )
        }
        
        print(f"✓ Defined {len(self.models)} models:")
        for name in self.models.keys():
            print(f"  - {name}")
        
        return self.models
    
    def train_models(self):
        """
        Train all defined models
        """
        print("\n" + "=" * 60)
        print("STEP 3: TRAINING MODELS")
        print("=" * 60)
        
        for name, model in self.models.items():
            print(f"\n✓ Training {name}...")
            
            # Train model
            model.fit(self.X_train_scaled, self.y_train)
            
            # Predictions
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, 
                                        cv=5, scoring='accuracy')
            
            # Store results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            print(f"  - Accuracy: {accuracy:.4f}")
            print(f"  - Precision: {precision:.4f}")
            print(f"  - Recall: {recall:.4f}")
            print(f"  - F1-Score: {f1:.4f}")
            print(f"  - CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Find best model based on accuracy
        self.best_model_name = max(self.results.keys(), 
                                   key=lambda x: self.results[x]['accuracy'])
        self.best_model = self.results[self.best_model_name]['model']
        
        print(f"\n{'='*60}")
        print(f"✓ BEST MODEL: {self.best_model_name}")
        print(f"  Accuracy: {self.results[self.best_model_name]['accuracy']:.4f}")
        print(f"{'='*60}")
        
        return self.results
    
    def evaluate_models(self):
        """
        Generate comprehensive evaluation metrics and visualizations
        """
        print("\n" + "=" * 60)
        print("STEP 4: MODEL EVALUATION")
        print("=" * 60)
        
        # Create comparison dataframe
        comparison_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'Accuracy': [self.results[m]['accuracy'] for m in self.results],
            'Precision': [self.results[m]['precision'] for m in self.results],
            'Recall': [self.results[m]['recall'] for m in self.results],
            'F1-Score': [self.results[m]['f1'] for m in self.results],
            'CV Mean': [self.results[m]['cv_mean'] for m in self.results]
        }).sort_values('Accuracy', ascending=False)
        
        print("\n✓ Model Comparison:")
        print(comparison_df.to_string(index=False))
        
        # Save comparison to CSV
        comparison_df.to_csv(f'{self.output_dir}/model_comparison.csv', index=False)
        print(f"\n✓ Saved comparison to {self.output_dir}/model_comparison.csv")
        
        # Create evaluation plots
        self._create_evaluation_plots()
        
        # Save detailed evaluation for best model
        self._save_best_model_evaluation()
        
        return comparison_df
    
    def _create_evaluation_plots(self):
        """
        Create and save evaluation visualizations
        """
        print("\n✓ Creating evaluation visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Model Comparison Bar Chart
        comparison_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'Accuracy': [self.results[m]['accuracy'] for m in self.results],
            'Precision': [self.results[m]['precision'] for m in self.results],
            'Recall': [self.results[m]['recall'] for m in self.results],
            'F1-Score': [self.results[m]['f1'] for m in self.results]
        })
        
        comparison_melted = comparison_df.melt(id_vars=['Model'], 
                                               value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'])
        sns.barplot(data=comparison_melted, x='Model', y='value', hue='variable', ax=axes[0, 0])
        axes[0, 0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Confusion Matrix for Best Model
        y_pred_best = self.results[self.best_model_name]['y_pred']
        cm = confusion_matrix(self.y_test, y_pred_best)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_title(f'Confusion Matrix - {self.best_model_name}', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('Actual')
        axes[0, 1].set_xticklabels(['Non-Diabetic', 'Diabetic'])
        axes[0, 1].set_yticklabels(['Non-Diabetic', 'Diabetic'])
        
        # Plot 3: ROC Curves
        for name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
                auc = roc_auc_score(self.y_test, result['y_pred_proba'])
                axes[1, 0].plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
        
        axes[1, 0].plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
        axes[1, 0].set_xlabel('False Positive Rate')
        axes[1, 0].set_ylabel('True Positive Rate')
        axes[1, 0].set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].legend(loc='lower right', fontsize=8)
        axes[1, 0].grid(alpha=0.3)
        
        # Plot 4: Feature Importance (if Random Forest is available)
        if 'Random Forest' in self.results:
            rf_model = self.results['Random Forest']['model']
            feature_importance = pd.DataFrame({
                'Feature': self.X.columns,
                'Importance': rf_model.feature_importances_
            }).sort_values('Importance', ascending=False).head(15)
            
            sns.barplot(data=feature_importance, x='Importance', y='Feature', 
                       palette='viridis', ax=axes[1, 1])
            axes[1, 1].set_title('Top 15 Feature Importance - Random Forest', 
                                 fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/model_evaluation_full.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"  - Saved plots to {self.output_dir}/model_evaluation_full.png")
    
    def _save_best_model_evaluation(self):
        """
        Save detailed evaluation results for the best model
        """
        best_result = self.results[self.best_model_name]
        y_pred_best = best_result['y_pred']
        
        with open(f'{self.output_dir}/best_model_evaluation.txt', 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("BEST MODEL EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Model: {self.best_model_name}\n")
            f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("PERFORMANCE METRICS:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Accuracy:  {best_result['accuracy']:.4f}\n")
            f.write(f"Precision: {best_result['precision']:.4f}\n")
            f.write(f"Recall:    {best_result['recall']:.4f}\n")
            f.write(f"F1-Score:  {best_result['f1']:.4f}\n")
            f.write(f"AUC-ROC:   {roc_auc_score(self.y_test, best_result['y_pred_proba']):.4f}\n\n")
            
            f.write("CROSS-VALIDATION SCORES:\n")
            f.write("-" * 40 + "\n")
            f.write(f"5-Fold CV Mean: {best_result['cv_mean']:.4f}\n")
            f.write(f"5-Fold CV Std:  {best_result['cv_std']:.4f}\n\n")
            
            f.write("CLASSIFICATION REPORT:\n")
            f.write("-" * 40 + "\n")
            f.write(classification_report(self.y_test, y_pred_best, 
                                         target_names=['Non-Diabetic', 'Diabetic']))
            
            f.write("\nCONFUSION MATRIX:\n")
            f.write("-" * 40 + "\n")
            cm = confusion_matrix(self.y_test, y_pred_best)
            f.write(f"True Negatives:  {cm[0,0]}\n")
            f.write(f"False Positives: {cm[0,1]}\n")
            f.write(f"False Negatives: {cm[1,0]}\n")
            f.write(f"True Positives:  {cm[1,1]}\n")
        
        print(f"\n✓ Saved evaluation to {self.output_dir}/best_model_evaluation.txt")
    
    def save_models(self):
        """
        Save the best model and scaler for production use
        """
        print("\n" + "=" * 60)
        print("STEP 5: SAVING MODELS")
        print("=" * 60)
        
        # Save best model
        joblib.dump(self.best_model, f'{self.output_dir}/diabetes_prediction_model.pkl')
        print(f"✓ Best model saved: {self.output_dir}/diabetes_prediction_model.pkl")
        
        # Save scaler
        joblib.dump(self.scaler, f'{self.output_dir}/scaler.pkl')
        print(f"✓ Scaler saved: {self.output_dir}/scaler.pkl")
        
        # Save all models (optional)
        all_models_dir = f'{self.output_dir}/all_models'
        os.makedirs(all_models_dir, exist_ok=True)
        for name, result in self.results.items():
            model_path = f'{all_models_dir}/{name.replace(" ", "_").lower()}.pkl'
            joblib.dump(result['model'], model_path)
        print(f"✓ All models saved to: {all_models_dir}/")
        
        return True
    
    def generate_report(self):
        """
        Generate final training report
        """
        print("\n" + "=" * 60)
        print("FINAL TRAINING REPORT")
        print("=" * 60)
        
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║           DIABETES PREDICTION MODEL - TRAINING REPORT        ║
╚══════════════════════════════════════════════════════════════╝

Dataset Information:
  - File: {os.path.basename(self.data_path)}
  - Total Samples: {len(self.df)}
  - Features Used: {self.X.shape[1]}
  - Training Samples: {self.X_train.shape[0]}
  - Testing Samples: {self.X_test.shape[0]}

Best Model: {self.best_model_name}
  - Accuracy:  {self.results[self.best_model_name]['accuracy']*100:.2f}%
  - Precision: {self.results[self.best_model_name]['precision']*100:.2f}%
  - Recall:    {self.results[self.best_model_name]['recall']*100:.2f}%
  - F1-Score:  {self.results[self.best_model_name]['f1']*100:.2f}%

Output Files Generated:
  1. model_comparison.csv - Comparison of all models
  2. model_evaluation_full.png - Performance visualizations
  3. best_model_evaluation.txt - Detailed evaluation metrics
  4. diabetes_prediction_model.pkl - Best model for production
  5. scaler.pkl - Feature scaler for preprocessing
  6. all_models/ - All trained models saved separately

Training completed successfully!
"""
        print(report)
        
        # Save report
        with open(f'{self.output_dir}/training_report.txt', 'w') as f:
            f.write(report)
        
        return report
    
    def run_full_pipeline(self):
        """
        Run the complete training pipeline
        """
        try:
            start_time = datetime.now()
            print("\n🚀 STARTING DIABETES MODEL TRAINING PIPELINE")
            print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            # Step 1: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 2: Define models
            self.define_models()
            
            # Step 3: Train models
            self.train_models()
            
            # Step 4: Evaluate models
            self.evaluate_models()
            
            # Step 5: Save models
            self.save_models()
            
            # Step 6: Generate report
            self.generate_report()
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            print(f"\n✅ TRAINING COMPLETED SUCCESSFULLY!")
            print(f"Duration: {duration:.2f} seconds")
            print(f"End Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            return True
            
        except Exception as e:
            print(f"\n❌ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """
    Main function to run the training pipeline
    """
    # Initialize trainer
    trainer = DiabetesModelTrainer(
        data_path='data/diabetesdataset-medicalrecords.csv',
        output_dir='outputs'
    )
    
    # Run full pipeline
    success = trainer.run_full_pipeline()
    
    if success:
        print("\n" + "=" * 60)
        print("🎉 MODEL IS READY FOR PRODUCTION DEPLOYMENT!")
        print("=" * 60)
        print("\nNext Steps:")
        print("  1. Integrate model with Figma UI using src/predict.py")
        print("  2. Push all changes to GitHub")
        print("  3. Update Trello with completed tasks")
        print("  4. Create presentation for final demo")
    else:
        print("\n⚠️ Training failed. Please check the error messages above.")


if __name__ == "__main__":
    main()