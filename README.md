<<<<<<< HEAD
# AI-Based Medical Analytics - Diabetes Risk Prediction

## Project Overview
This project implements an AI-based medical analytics system for predicting diabetes risk using patient health data. The system uses machine learning algorithms to analyze clinical features and provide risk assessments.

## Problem Statement
Diabetes is a chronic disease affecting millions worldwide. Early detection can significantly improve treatment outcomes. This system aims to predict diabetes risk based on patient medical measurements, enabling early intervention and preventive care.

## Dataset Information
- **Source**: Diabetes Medical Records Dataset
- **Size**: 768 patient records
- **Features**: 8 clinical measurements
- **Target**: Binary (0 = Non-Diabetic, 1 = Diabetic)

### Features
| Feature | Description | Range |
|---------|-------------|-------|
| Pregnancies | Number of times pregnant | 0-17 |
| Glucose | Plasma glucose concentration | 0-199 mg/dL |
| BloodPressure | Diastolic blood pressure | 0-122 mm Hg |
| SkinThickness | Triceps skin fold thickness | 0-99 mm |
| Insulin | 2-Hour serum insulin | 0-846 µU/mL |
| BMI | Body Mass Index | 0-67.1 kg/m² |
| DiabetesPedigreeFunction | Diabetes family history score | 0.078-2.42 |
| Age | Age in years | 21-81 |

## Model Performance

### Best Model: Random Forest Classifier
| Metric | Score |
|--------|-------|
| Accuracy | 78.57% |
| Precision | 74.29% |
| Recall | 68.42% |
| F1-Score | 71.23% |
| ROC-AUC | 0.84 |

### Model Comparison
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.7857 | 0.7273 | 0.7105 | 0.7188 |
| Random Forest | 0.7857 | 0.7429 | 0.6842 | 0.7123 |
| SVM | 0.7792 | 0.7273 | 0.6842 | 0.7051 |

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. Clone the repository:
```bash
git clone https://github.com/yourusername/AAIT-Capstone-Project.git
cd AAIT-Capstone-Project
=======
# AAIT-MINI-PROJECT
# 👨‍💻 About the Author  **Mahesh Kaparapu**   *Student ID: 23/5451*   *Data Analytics Fresher | AI Enthusiast*  Hi! I'm Mahesh, a passionate data analytics student at AAIT with a keen interest in building AI solutions for real-world problems, especially in healthcare. 
>>>>>>> 2758d975ce8abfddad87f02333bb2c0aa45e5042
