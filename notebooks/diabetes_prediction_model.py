# diabetes_prediction_model.py - Enhanced Version with Beautiful Visualizations
# Complete Diabetes Prediction Model with Attractive Analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             auc, mean_absolute_error, mean_squared_error)
import warnings
import os
import joblib
from scipy import stats

warnings.filterwarnings('ignore')

# Set up paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_path = os.path.join(project_root, 'data', 'diabetesdataset-medicalrecords.csv')
output_dir = os.path.join(project_root, 'outputs')

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# Set beautiful style for all plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
sns.set_context("talk", font_scale=1.1)

# Set custom color palette
custom_colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22', '#34495e']
sns.set_palette(custom_colors)

print("=" * 80)
print("🌟 DIABETES PREDICTION MODEL - ADVANCED ANALYTICS DASHBOARD 🌟")
print("=" * 80)
print(f"Start Time: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# ============================================================================
# STEP 1: LOAD AND INSPECT DATASET
# ============================================================================
print("📊 STEP 1: LOADING AND INSPECTING DATASET")
print("-" * 60)

df = pd.read_csv(data_path)

print(f"✓ Dataset loaded successfully")
print(f"  • Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  • Features: {', '.join(df.columns[:-1])}")
print(f"  • Target: {df.columns[-1]} (0 = Non-Diabetic, 1 = Diabetic)")

# ============================================================================
# STEP 2: COMPREHENSIVE EDA WITH BEAUTIFUL VISUALIZATIONS
# ============================================================================
print("\n📈 STEP 2: EXPLORATORY DATA ANALYSIS")
print("-" * 60)

# Create a large figure for multiple plots
fig = plt.figure(figsize=(20, 24))

# 1. Distribution of Target Variable (Pie Chart with Explosion)
ax1 = plt.subplot(4, 4, 1)
outcome_counts = df['Outcome'].value_counts()
explode = (0.05, 0.05)
colors_pie = ['#2ecc71', '#e74c3c']
wedges, texts, autotexts = ax1.pie(outcome_counts.values, 
                                   labels=['Non-Diabetic', 'Diabetic'],
                                   autopct='%1.1f%%',
                                   colors=colors_pie,
                                   explode=explode,
                                   shadow=True,
                                   startangle=90,
                                   textprops={'fontsize': 12, 'fontweight': 'bold'})
ax1.set_title('Diabetes Prevalence', fontsize=16, fontweight='bold', pad=20)

# 2. Donut Chart for Target Variable
ax2 = plt.subplot(4, 4, 2)
colors_donut = ['#3498db', '#e74c3c']
wedges, texts, autotexts = ax2.pie(outcome_counts.values, 
                                   autopct='%1.1f%%',
                                   colors=colors_donut,
                                   startangle=90,
                                   wedgeprops=dict(width=0.3))
ax2.set_title('Distribution (Donut Style)', fontsize=16, fontweight='bold', pad=20)
ax2.legend(wedges, ['Non-Diabetic', 'Diabetic'], title="Outcome", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))

# 3. Count Plot with Annotations
ax3 = plt.subplot(4, 4, 3)
sns.countplot(data=df, x='Outcome', ax=ax3, palette=['#2ecc71', '#e74c3c'])
ax3.set_title('Patient Distribution by Diabetes Status', fontsize=14, fontweight='bold')
ax3.set_xlabel('Diabetes Outcome')
ax3.set_ylabel('Count')
ax3.set_xticklabels(['Non-Diabetic', 'Diabetic'])
# Add value labels
for i, v in enumerate(outcome_counts.values):
    ax3.text(i, v + 5, str(v), ha='center', fontweight='bold', fontsize=12)

# 4. Distribution of Key Features (Histograms)
ax4 = plt.subplot(4, 4, 4)
features_to_plot = ['Glucose', 'BMI', 'Age', 'BloodPressure']
df[features_to_plot].hist(bins=30, figsize=(20, 16), ax=ax4, color='#3498db', edgecolor='black', linewidth=1.5)
ax4.set_title('Feature Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()

# 5. Box Plots - Feature Distribution by Outcome
ax5 = plt.subplot(4, 4, 5)
df_melted = pd.melt(df, id_vars=['Outcome'], value_vars=features_to_plot)
sns.boxplot(data=df_melted, x='variable', y='value', hue='Outcome', ax=ax5, palette=['#2ecc71', '#e74c3c'])
ax5.set_title('Feature Distribution by Diabetes Status', fontsize=14, fontweight='bold')
ax5.set_xlabel('Features')
ax5.set_ylabel('Values')
ax5.legend(title='Outcome', labels=['Non-Diabetic', 'Diabetic'])
ax5.tick_params(axis='x', rotation=45)

# 6. Violin Plots (More detailed than box plots)
ax6 = plt.subplot(4, 4, 6)
sns.violinplot(data=df_melted, x='variable', y='value', hue='Outcome', split=True, ax=ax6, palette=['#2ecc71', '#e74c3c'])
ax6.set_title('Violin Plots - Feature Distribution', fontsize=14, fontweight='bold')
ax6.set_xlabel('Features')
ax6.set_ylabel('Values')
ax6.tick_params(axis='x', rotation=45)

# 7. Correlation Heatmap (Enhanced)
ax7 = plt.subplot(4, 4, (7, 8))
correlation_matrix = df.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=2, ax=ax7,
            cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"})
ax7.set_title('Feature Correlation Heatmap\n(Upper triangle masked)', fontsize=14, fontweight='bold', pad=20)

# 8. Feature Correlation with Target (Bar Chart)
ax8 = plt.subplot(4, 4, 9)
corr_with_outcome = correlation_matrix['Outcome'].drop('Outcome').sort_values(ascending=True)
colors_bar = ['#e74c3c' if x < 0 else '#2ecc71' for x in corr_with_outcome.values]
ax8.barh(corr_with_outcome.index, corr_with_outcome.values, color=colors_bar, edgecolor='black', linewidth=1)
ax8.set_title('Feature Correlation with Diabetes Outcome', fontsize=14, fontweight='bold')
ax8.set_xlabel('Correlation Coefficient')
ax8.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax8.axvline(x=0.2, color='gray', linestyle='--', alpha=0.5)
ax8.axvline(x=-0.2, color='gray', linestyle='--', alpha=0.5)

# 9. Pairplot for Selected Features (Scatter Matrix)
ax9 = plt.subplot(4, 4, (10, 12))
selected_features = ['Glucose', 'BMI', 'Age', 'Insulin', 'Outcome']
pairplot_data = df[selected_features]
sns.pairplot(pairplot_data, hue='Outcome', palette=['#2ecc71', '#e74c3c'], diag_kind='kde', plot_kws={'alpha': 0.6})
plt.suptitle('Feature Relationships - Pairwise Analysis', y=1.02, fontsize=16, fontweight='bold')

# 10. KDE Plots for Glucose and BMI by Outcome
ax10 = plt.subplot(4, 4, 13)
for outcome in [0, 1]:
    subset = df[df['Outcome'] == outcome]
    sns.kdeplot(data=subset, x='Glucose', label=f'{"Non-Diabetic" if outcome == 0 else "Diabetic"}', 
                fill=True, alpha=0.5, ax=ax10)
ax10.set_title('Glucose Level Distribution by Diabetes Status', fontsize=14, fontweight='bold')
ax10.set_xlabel('Glucose Level')
ax10.set_ylabel('Density')
ax10.legend()

ax11 = plt.subplot(4, 4, 14)
for outcome in [0, 1]:
    subset = df[df['Outcome'] == outcome]
    sns.kdeplot(data=subset, x='BMI', label=f'{"Non-Diabetic" if outcome == 0 else "Diabetic"}', 
                fill=True, alpha=0.5, ax=ax11)
ax11.set_title('BMI Distribution by Diabetes Status', fontsize=14, fontweight='bold')
ax11.set_xlabel('BMI')
ax11.set_ylabel('Density')
ax11.legend()

# 11. Age Distribution by Outcome (Stacked Histogram)
ax12 = plt.subplot(4, 4, 15)
bins = np.linspace(df['Age'].min(), df['Age'].max(), 30)
ax12.hist([df[df['Outcome']==0]['Age'], df[df['Outcome']==1]['Age']], 
          bins=bins, label=['Non-Diabetic', 'Diabetic'],  # type: ignore
          color=['#2ecc71', '#e74c3c'], alpha=0.7, stacked=True) # type: ignore
ax12.set_title('Age Distribution - Stacked View', fontsize=14, fontweight='bold')
ax12.set_xlabel('Age')
ax12.set_ylabel('Count')
ax12.legend()

# 12. Box Plot - Age vs Outcome with Stats
ax13 = plt.subplot(4, 4, 16)
sns.boxplot(data=df, x='Outcome', y='Age', ax=ax13, palette=['#2ecc71', '#e74c3c'])
ax13.set_title('Age Distribution by Outcome', fontsize=14, fontweight='bold')
ax13.set_xlabel('Diabetes Outcome')
ax13.set_ylabel('Age')
ax13.set_xticklabels(['Non-Diabetic', 'Diabetic'])

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comprehensive_eda_dashboard.png'), dpi=300, bbox_inches='tight')
plt.show()
print(f"✓ Comprehensive EDA dashboard saved to outputs/")

# ============================================================================
# STEP 3: ADVANCED DATA CLEANING & FEATURE ENGINEERING
# ============================================================================
print("\n🔧 STEP 3: DATA CLEANING & FEATURE ENGINEERING")
print("-" * 60)

df_clean = df.copy()
medical_cols_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# Replace zeros with NaN
for col in medical_cols_replace:
    df_clean[col] = df_clean[col].replace(0, np.nan)

# Impute with median
for col in medical_cols_replace:
    df_clean[col].fillna(df_clean[col].median(), inplace=True)

# Create advanced features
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

df_clean['BMI_Category'] = df_clean['BMI'].apply(bmi_category)

# Age Group
def age_group(age):
    if age < 30:
        return 'Young'
    elif age < 50:
        return 'Middle'
    else:
        return 'Senior'

df_clean['Age_Group'] = df_clean['Age'].apply(age_group)

# Glucose Category
def glucose_category(glucose):
    if glucose < 100:
        return 'Normal'
    elif glucose < 126:
        return 'Prediabetes'
    else:
        return 'Diabetes'

df_clean['Glucose_Category'] = df_clean['Glucose'].apply(glucose_category)

# Advanced Features
df_clean['Glucose_BMI_Ratio'] = df_clean['Glucose'] / (df_clean['BMI'] + 1)
df_clean['Age_Pregnancies_Interaction'] = df_clean['Age'] * (df_clean['Pregnancies'] + 1)
df_clean['BMI_Age_Product'] = df_clean['BMI'] * df_clean['Age']
df_clean['Insulin_Glucose_Ratio'] = df_clean['Insulin'] / (df_clean['Glucose'] + 1)
df_clean['Risk_Score'] = (df_clean['Glucose'] * 0.3 + df_clean['BMI'] * 0.3 + 
                          df_clean['Age'] * 0.2 + df_clean['DiabetesPedigreeFunction'] * 0.2)

print(f"✓ Created {len(df_clean.columns) - len(df.columns)} new features")
print(f"  • BMI Categories: Underweight, Normal, Overweight, Obese")
print(f"  • Age Groups: Young (<30), Middle (30-50), Senior (>50)")
print(f"  • Glucose Categories: Normal, Prediabetes, Diabetes")
print(f"  • Interaction Features: Glucose/BMI Ratio, Age×Pregnancies, Risk Score")

# ============================================================================
# STEP 4: ADVANCED VISUALIZATIONS FOR ENGINEERED FEATURES
# ============================================================================
print("\n🎨 STEP 4: ENGINEERED FEATURES VISUALIZATION")
print("-" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. BMI Category Distribution
bmi_counts = df_clean['BMI_Category'].value_counts()
colors_bmi = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c']
axes[0, 0].bar(bmi_counts.index, bmi_counts.values, color=colors_bmi, edgecolor='black', linewidth=1.5)
axes[0, 0].set_title('BMI Category Distribution', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Count')
for i, v in enumerate(bmi_counts.values):
    axes[0, 0].text(i, v + 5, str(v), ha='center', fontweight='bold')

# 2. Age Group Distribution
age_counts = df_clean['Age_Group'].value_counts()
axes[0, 1].pie(age_counts.values, labels=age_counts.index, autopct='%1.1f%%', 
               colors=['#3498db', '#f39c12', '#e74c3c'], explode=(0.05, 0.05, 0.05), shadow=True)
axes[0, 1].set_title('Age Group Distribution', fontsize=14, fontweight='bold')

# 3. Glucose Category by Outcome
glucose_outcome = pd.crosstab(df_clean['Glucose_Category'], df_clean['Outcome'])
glucose_outcome.plot(kind='bar', ax=axes[0, 2], color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0, 2].set_title('Glucose Category by Diabetes Outcome', fontsize=14, fontweight='bold')
axes[0, 2].set_xlabel('Glucose Category')
axes[0, 2].set_ylabel('Count')
axes[0, 2].legend(['Non-Diabetic', 'Diabetic'])
axes[0, 2].tick_params(axis='x', rotation=45)

# 4. Risk Score Distribution by Outcome
for outcome in [0, 1]:
    subset = df_clean[df_clean['Outcome'] == outcome]
    axes[1, 0].hist(subset['Risk_Score'], bins=30, alpha=0.6, label=f'{"Non-Diabetic" if outcome==0 else "Diabetic"}', 
                    color=['#2ecc71', '#e74c3c'][outcome])
axes[1, 0].set_title('Risk Score Distribution by Outcome', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Risk Score')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# 5. BMI Category vs Outcome
bmi_outcome = pd.crosstab(df_clean['BMI_Category'], df_clean['Outcome'])
bmi_outcome_percentage = bmi_outcome.div(bmi_outcome.sum(axis=1), axis=0) * 100
bmi_outcome_percentage.plot(kind='bar', stacked=True, ax=axes[1, 1], color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[1, 1].set_title('BMI Category vs Diabetes (Stacked %)', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('BMI Category')
axes[1, 1].set_ylabel('Percentage')
axes[1, 1].legend(['Non-Diabetic', 'Diabetic'])
axes[1, 1].tick_params(axis='x', rotation=45)

# 6. Correlation with Engineered Features
engineered_features = ['Glucose_BMI_Ratio', 'Age_Pregnancies_Interaction', 'BMI_Age_Product', 
                       'Insulin_Glucose_Ratio', 'Risk_Score']
corr_engineered = df_clean[engineered_features + ['Outcome']].corr()['Outcome'].drop('Outcome').sort_values()
colors_corr = ['#e74c3c' if x < 0 else '#2ecc71' for x in corr_engineered.values]
axes[1, 2].barh(corr_engineered.index, corr_engineered.values, color=colors_corr, edgecolor='black')
axes[1, 2].set_title('Engineered Features Correlation with Outcome', fontsize=14, fontweight='bold')
axes[1, 2].set_xlabel('Correlation Coefficient')
axes[1, 2].axvline(x=0, color='black', linestyle='-', linewidth=1)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'engineered_features_analysis.png'), dpi=300, bbox_inches='tight')
plt.show()
print(f"✓ Engineered features visualization saved")

# ============================================================================
# STEP 5: MODEL PREPARATION
# ============================================================================
print("\n🤖 STEP 5: MODEL PREPARATION")
print("-" * 60)

# Encode categorical features
df_encoded = pd.get_dummies(df_clean, columns=['BMI_Category', 'Age_Group', 'Glucose_Category'], drop_first=True)

# Prepare features
feature_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                   'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
                   'Glucose_BMI_Ratio', 'Age_Pregnancies_Interaction', 
                   'BMI_Age_Product', 'Insulin_Glucose_Ratio', 'Risk_Score']

# Add encoded features
encoded_features = [col for col in df_encoded.columns if any(cat in col for cat in ['BMI_Category', 'Age_Group', 'Glucose_Category'])]
feature_columns = feature_columns + encoded_features

X = df_encoded[feature_columns]
y = df_encoded['Outcome']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = RobustScaler()  # More robust to outliers
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Testing set: {X_test.shape[0]} samples")
print(f"✓ Features: {X.shape[1]} features")
print(f"✓ Class balance - Train: {y_train.value_counts().to_dict()}")
print(f"✓ Class balance - Test: {y_test.value_counts().to_dict()}")

# ============================================================================
# STEP 6: MODEL TRAINING WITH MULTIPLE ALGORITHMS
# ============================================================================
print("\n🚀 STEP 6: MODEL TRAINING")
print("-" * 60)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=200, max_depth=10, class_weight='balanced'),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=150, learning_rate=0.1),
    'SVM': SVC(random_state=42, probability=True, class_weight='balanced')
}

results = {}
best_model = None
best_accuracy = 0

for name, model in models.items():
    print(f"\n📊 Training {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc_score,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"  ✓ Accuracy: {accuracy:.4f}")
    print(f"  ✓ Precision: {precision:.4f}")
    print(f"  ✓ Recall: {recall:.4f}")
    print(f"  ✓ F1-Score: {f1:.4f}")
    print(f"  ✓ AUC-ROC: {auc_score:.4f}" if auc_score else "")
    print(f"  ✓ CV Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = name

print(f"\n{'='*60}")
print(f"🏆 BEST MODEL: {best_model} with Accuracy: {best_accuracy:.4f}")
print(f"{'='*60}")

# ============================================================================
# STEP 7: COMPREHENSIVE MODEL EVALUATION VISUALIZATIONS
# ============================================================================
print("\n📊 STEP 7: MODEL EVALUATION VISUALIZATIONS")
print("-" * 60)

# Create a large dashboard for model evaluation
fig = plt.figure(figsize=(20, 24))

# 1. Model Comparison Bar Chart
ax1 = plt.subplot(4, 4, 1)
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results],
    'Precision': [results[m]['precision'] for m in results],
    'Recall': [results[m]['recall'] for m in results],
    'F1-Score': [results[m]['f1'] for m in results],
    'AUC-ROC': [results[m]['auc'] for m in results]
})
comparison_melted = comparison_df.melt(id_vars=['Model'], value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'])
sns.barplot(data=comparison_melted, x='Model', y='value', hue='variable', ax=ax1, palette='Set2')
ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim(0, 1)
ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax1.tick_params(axis='x', rotation=45)

# 2. Confusion Matrix for Best Model
ax2 = plt.subplot(4, 4, 2)
cm = confusion_matrix(y_test, results[best_model]['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2, cbar_kws={'label': 'Count'})
ax2.set_title(f'Confusion Matrix - {best_model}', fontsize=14, fontweight='bold')
ax2.set_xlabel('Predicted')
ax2.set_ylabel('Actual')
ax2.set_xticklabels(['Non-Diabetic', 'Diabetic'])
ax2.set_yticklabels(['Non-Diabetic', 'Diabetic'])

# 3. ROC Curves for All Models
ax3 = plt.subplot(4, 4, 3)
for name, result in results.items():
    if result['y_pred_proba'] is not None:
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        auc_val = result['auc']
        ax3.plot(fpr, tpr, label=f'{name} (AUC = {auc_val:.3f})', linewidth=2)
ax3.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate')
ax3.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
ax3.legend(loc='lower right', fontsize=8)
ax3.grid(alpha=0.3)

# 4. Precision-Recall Curves
ax4 = plt.subplot(4, 4, 4)
for name, result in results.items():
    if result['y_pred_proba'] is not None:
        precision, recall, _ = precision_recall_curve(y_test, result['y_pred_proba'])
        pr_auc = auc(recall, precision)
        ax4.plot(recall, precision, label=f'{name} (PR-AUC = {pr_auc:.3f})', linewidth=2)
ax4.set_xlabel('Recall')
ax4.set_ylabel('Precision')
ax4.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
ax4.legend(loc='lower left', fontsize=8)
ax4.grid(alpha=0.3)

# 5. Feature Importance - Random Forest
ax5 = plt.subplot(4, 4, (5, 6))
if 'Random Forest' in results:
    rf_model = results['Random Forest']['model']
    feature_importance = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False).head(15)
    
    colors_imp = plt.cm.viridis(np.linspace(0, 1, len(feature_importance))) # type: ignore
    ax5.barh(range(len(feature_importance)), feature_importance['Importance'].values, color=colors_imp)
    ax5.set_yticks(range(len(feature_importance)))
    ax5.set_yticklabels(feature_importance['Feature'].values)
    ax5.set_xlabel('Importance Score')
    ax5.set_title('Top 15 Feature Importance - Random Forest', fontsize=14, fontweight='bold')
    ax5.invert_yaxis()

# 6. Learning Curves
ax6 = plt.subplot(4, 4, (7, 8))
best_model_obj = results[best_model]['model']
train_sizes, train_scores, test_scores = learning_curve( # type: ignore
    best_model_obj, X_train_scaled, y_train, cv=5, 
    train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
)
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

ax6.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
ax6.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='red')
ax6.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
ax6.plot(train_sizes, test_mean, 'o-', color='red', label='Cross-Validation Score')
ax6.set_xlabel('Training Examples')
ax6.set_ylabel('Accuracy Score')
ax6.set_title(f'Learning Curves - {best_model}', fontsize=14, fontweight='bold')
ax6.legend(loc='best')
ax6.grid(alpha=0.3)

# 7. Prediction Probability Distribution
ax7 = plt.subplot(4, 4, 9)
y_pred_proba_best = results[best_model]['y_pred_proba']
ax7.hist(y_pred_proba_best[y_test == 0], bins=30, alpha=0.6, label='Non-Diabetic (Actual)', color='#2ecc71', density=True)
ax7.hist(y_pred_proba_best[y_test == 1], bins=30, alpha=0.6, label='Diabetic (Actual)', color='#e74c3c', density=True)
ax7.axvline(x=0.5, color='black', linestyle='--', linewidth=2)
ax7.set_xlabel('Predicted Probability')
ax7.set_ylabel('Density')
ax7.set_title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
ax7.legend()

# 8. Calibration Plot
ax8 = plt.subplot(4, 4, 10)
from sklearn.calibration import calibration_curve
for name, result in results.items():
    if result['y_pred_proba'] is not None:
        prob_true, prob_pred = calibration_curve(y_test, result['y_pred_proba'], n_bins=10)
        ax8.plot(prob_pred, prob_true, marker='o', label=name, linewidth=2)
ax8.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
ax8.set_xlabel('Mean Predicted Probability')
ax8.set_ylabel('Fraction of Positives')
ax8.set_title('Calibration Curves', fontsize=14, fontweight='bold')
ax8.legend(loc='best', fontsize=8)
ax8.grid(alpha=0.3)

# 9. Cross-Validation Scores Box Plot
ax9 = plt.subplot(4, 4, 11)
cv_results = {}
for name, result in results.items():
    cv_scores = cross_val_score(result['model'], X_train_scaled, y_train, cv=5)
    cv_results[name] = cv_scores
ax9.boxplot(cv_results.values(), labels=cv_results.keys()) # type: ignore
ax9.set_title('Cross-Validation Scores Distribution', fontsize=14, fontweight='bold')
ax9.set_ylabel('Accuracy')
ax9.tick_params(axis='x', rotation=45)

# 10. Confusion Matrix Metrics Heatmap
ax10 = plt.subplot(4, 4, 12)
metrics_data = []
for name, result in results.items():
    metrics_data.append([result['accuracy'], result['precision'], result['recall'], result['f1'], result['auc']])
metrics_df = pd.DataFrame(metrics_data, index=list(results.keys()), 
                          columns=['Accuracy', 'Precision', 'Recall', 'F1', 'AUC'])
sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax10, cbar_kws={'label': 'Score'})
ax10.set_title('Model Performance Heatmap', fontsize=14, fontweight='bold')

# 11. Radar Chart for Model Comparison
ax11 = plt.subplot(4, 4, (13, 14), projection='polar')
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

for name, result in results.items():
    values = [result['accuracy'], result['precision'], result['recall'], result['f1'], result['auc']]
    values += values[:1]
    ax11.plot(angles, values, 'o-', linewidth=2, label=name)
    ax11.fill(angles, values, alpha=0.1)
ax11.set_xticks(angles[:-1])
ax11.set_xticklabels(metrics)
ax11.set_title('Radar Chart - Model Comparison', fontsize=14, fontweight='bold', pad=20)
ax11.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

# 12. Error Analysis
ax12 = plt.subplot(4, 4, (15, 16))
errors = y_test != results[best_model]['y_pred']
error_indices = np.where(errors)[0]
if len(error_indices) > 0:
    error_df = pd.DataFrame(X_test.iloc[error_indices], columns=feature_columns)
    error_df['Actual'] = y_test.iloc[error_indices].values
    error_df['Predicted'] = results[best_model]['y_pred'][errors]
    
    # Show top features where errors occur
    error_means = error_df[feature_columns].mean()
    overall_means = X[feature_columns].mean()
    error_ratio = (error_means / overall_means).sort_values(ascending=False).head(10)
    colors_error = ['#e74c3c' if x > 1 else '#2ecc71' for x in error_ratio.values]
    ax12.barh(range(len(error_ratio)), error_ratio.values, color=colors_error)
    ax12.set_yticks(range(len(error_ratio)))
    ax12.set_yticklabels(error_ratio.index)
    ax12.set_xlabel('Error Ratio (Error Mean / Overall Mean)')
    ax12.set_title('Features with Highest Error Rates', fontsize=14, fontweight='bold')
    ax12.axvline(x=1, color='black', linestyle='--', linewidth=1)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'comprehensive_model_evaluation.png'), dpi=300, bbox_inches='tight')
plt.show()
print(f"✓ Comprehensive model evaluation saved")

# ============================================================================
# STEP 8: SAVE MODELS AND RESULTS
# ============================================================================
print("\n💾 STEP 8: SAVING MODELS AND RESULTS")
print("-" * 60)

# Save best model
joblib.dump(results[best_model]['model'], os.path.join(output_dir, 'diabetes_prediction_model.pkl'))
joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))

# Save all models
all_models_dir = os.path.join(output_dir, 'all_models')
os.makedirs(all_models_dir, exist_ok=True)
for name, result in results.items():
    joblib.dump(result['model'], os.path.join(all_models_dir, f'{name.replace(" ", "_").lower()}.pkl'))

# Save comparison dataframe
comparison_df.to_csv(os.path.join(output_dir, 'model_comparison.csv'), index=False)

# Save evaluation report
with open(os.path.join(output_dir, 'final_evaluation_report.txt'), 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("DIABETES PREDICTION MODEL - FINAL EVALUATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Training Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Dataset: diabetesdataset-medicalrecords.csv\n")
    f.write(f"Total Samples: {len(df)}\n")
    f.write(f"Features Used: {X.shape[1]}\n\n")
    
    f.write("BEST MODEL RESULTS\n")
    f.write("-" * 40 + "\n")
    f.write(f"Model: {best_model}\n")
    f.write(f"Accuracy: {best_accuracy:.4f}\n")
    f.write(f"Precision: {results[best_model]['precision']:.4f}\n")
    f.write(f"Recall: {results[best_model]['recall']:.4f}\n")
    f.write(f"F1-Score: {results[best_model]['f1']:.4f}\n")
    f.write(f"AUC-ROC: {results[best_model]['auc']:.4f}\n\n")
    
    f.write("ALL MODELS COMPARISON\n")
    f.write("-" * 40 + "\n")
    f.write(comparison_df.to_string(index=False))
    f.write("\n\n")
    
    f.write("CLASSIFICATION REPORT - BEST MODEL\n")
    f.write("-" * 40 + "\n")
    f.write(classification_report(y_test, results[best_model]['y_pred'], 
                                   target_names=['Non-Diabetic', 'Diabetic'])) # type: ignore

print(f"✓ Best model saved: {os.path.join(output_dir, 'diabetes_prediction_model.pkl')}")
print(f"✓ Scaler saved: {os.path.join(output_dir, 'scaler.pkl')}")
print(f"✓ All models saved in: {all_models_dir}/")
print(f"✓ Comparison saved: {os.path.join(output_dir, 'model_comparison.csv')}")
print(f"✓ Report saved: {os.path.join(output_dir, 'final_evaluation_report.txt')}")

# ============================================================================
# STEP 9: FINAL SUMMARY DASHBOARD
# ============================================================================
print("\n🎯 STEP 9: FINAL SUMMARY DASHBOARD")
print("-" * 60)

# Create final summary visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Diabetes Prediction Model - Executive Summary', fontsize=18, fontweight='bold', y=0.98)

# 1. Model Performance Gauge (Donut Chart)
ax1 = axes[0, 0]
best_accuracy = results[best_model]['accuracy']
colors_gauge = ['#2ecc71', '#e74c3c', '#95a5a6']
gauge_data = [best_accuracy, 1 - best_accuracy]
wedges, texts, autotexts = ax1.pie(gauge_data, labels=[f'Accuracy\n{best_accuracy*100:.1f}%', ''], 
                                    autopct='%1.1f%%', colors=colors_gauge[:2], startangle=90,
                                    wedgeprops=dict(width=0.3))
ax1.set_title(f'Model Performance\n{best_model}', fontsize=14, fontweight='bold')

# 2. Key Metrics Bar Chart
ax2 = axes[0, 1]
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
values = [results[best_model]['accuracy'], results[best_model]['precision'], 
          results[best_model]['recall'], results[best_model]['f1'], results[best_model]['auc']]
colors_metrics = plt.cm.Set3(np.linspace(0, 1, len(metrics))) # type: ignore
bars = ax2.bar(metrics, values, color=colors_metrics, edgecolor='black', linewidth=1.5)
ax2.set_ylim(0, 1)
ax2.set_ylabel('Score')
ax2.set_title(f'Key Performance Metrics - {best_model}', fontsize=14, fontweight='bold')
for bar, val in zip(bars, values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
             f'{val*100:.1f}%', ha='center', fontweight='bold')

# 3. Feature Importance Summary
ax3 = axes[1, 0]
if 'Random Forest' in results:
    feature_importance = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': results['Random Forest']['model'].feature_importances_
    }).sort_values('Importance', ascending=False).head(8)
    colors_imp = plt.cm.viridis(np.linspace(0, 1, len(feature_importance))) # type: ignore
    ax3.barh(range(len(feature_importance)), feature_importance['Importance'].values, color=colors_imp)
    ax3.set_yticks(range(len(feature_importance)))
    ax3.set_yticklabels(feature_importance['Feature'].values)
    ax3.set_xlabel('Importance Score')
    ax3.set_title('Top 8 Most Important Features', fontsize=14, fontweight='bold')
    ax3.invert_yaxis()

# 4. Dataset Statistics
ax4 = axes[1, 1]
stats_data = {
    'Total Patients': len(df),
    'Diabetic': df['Outcome'].sum(),
    'Non-Diabetic': len(df) - df['Outcome'].sum(),
    'Features': X.shape[1],
    'Model Type': 'Classification'
}
ax4.axis('off')
ax4.text(0.1, 0.9, '📊 Dataset Statistics', fontsize=14, fontweight='bold', transform=ax4.transAxes)
y_pos = 0.8
for key, value in stats_data.items():
    ax4.text(0.1, y_pos, f'{key}:', fontsize=12, fontweight='bold', transform=ax4.transAxes)
    ax4.text(0.5, y_pos, str(value), fontsize=12, transform=ax4.transAxes)
    y_pos -= 0.1

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'executive_summary.png'), dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 80)
print(f"\n📊 DATASET SUMMARY:")
print(f"   • Total Records: {len(df)}")
print(f"   • Features: {X.shape[1]} (including engineered features)")
print(f"   • Diabetic Patients: {df['Outcome'].sum()} ({df['Outcome'].mean()*100:.1f}%)")
print(f"   • Non-Diabetic: {len(df)-df['Outcome'].sum()} ({(1-df['Outcome'].mean())*100:.1f}%)")

print(f"\n🤖 MODEL PERFORMANCE:")
print(f"   • Best Model: {best_model}")
print(f"   • Accuracy: {best_accuracy*100:.2f}%")
print(f"   • Precision: {results[best_model]['precision']*100:.2f}%")
print(f"   • Recall: {results[best_model]['recall']*100:.2f}%")
print(f"   • F1-Score: {results[best_model]['f1']*100:.2f}%")
print(f"   • AUC-ROC: {results[best_model]['auc']*100:.2f}%")

print(f"\n📁 OUTPUT FILES GENERATED:")
print(f"   📊 comprehensive_eda_dashboard.png - EDA visualizations")
print(f"   🔧 engineered_features_analysis.png - Engineered features analysis")
print(f"   📈 comprehensive_model_evaluation.png - Model evaluation dashboard")
print(f"   📋 executive_summary.png - Executive summary dashboard")
print(f"   💾 diabetes_prediction_model.pkl - Best model for deployment")
print(f"   📊 model_comparison.csv - All models comparison")
print(f"   📄 final_evaluation_report.txt - Detailed evaluation report")

print(f"\n✅ AAIT EXP-16 CAPSTONE BUILD PHASE COMPLETED!")
print("=" * 80)