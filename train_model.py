import pandas as pd
import numpy as np
import os
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score, f1_score

def train_maintenance_models():
    # 1. Load data
    data_path = os.path.join(os.path.dirname(__file__), 'machine_data.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}. Run generate_data.py first.")
        
    df = pd.read_csv(data_path)
    
    print("Dataset loaded successfully.")
    print(f"Shape: {df.shape}")
    
    # 2. Define Features and Targets
    # Input features
    features = ['Type', 'Air_Temperature_K', 'Process_Temperature_K', 'Rotational_Speed_RPM', 'Torque_Nm', 'Tool_Wear_Min']
    X = df[features]
    
    # Targets
    y_binary = df['Machine_Failure']
    y_multi = df['Failure_Type']
    
    # Define preprocessing for numerical and categorical features
    numeric_features = ['Air_Temperature_K', 'Process_Temperature_K', 'Rotational_Speed_RPM', 'Torque_Nm', 'Tool_Wear_Min']
    categorical_features = ['Type']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ])
    
    # 3. Train-Test Split (use the same split for binary and multi-class)
    X_train, X_test, y_bin_train, y_bin_test, y_mul_train, y_mul_test = train_test_split(
        X, y_binary, y_multi, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    # 4. Train Binary Classifier (Predict Failure vs No Failure)
    print("\n--- Training Binary Classifier (Machine Failure Prediction) ---")
    binary_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            class_weight='balanced', 
            max_depth=12,
            min_samples_split=5
        ))
    ])
    
    binary_pipeline.fit(X_train, y_bin_train)
    y_bin_pred = binary_pipeline.predict(X_test)
    y_bin_proba = binary_pipeline.predict_proba(X_test)[:, 1]
    
    # Evaluate Binary Classifier
    bin_accuracy = accuracy_score(y_bin_test, y_bin_pred)
    bin_f1 = f1_score(y_bin_test, y_bin_pred)
    bin_roc_auc = roc_auc_score(y_bin_test, y_bin_proba)
    
    print(f"Binary Model Accuracy: {bin_accuracy:.4f}")
    print(f"Binary Model F1 Score: {bin_f1:.4f}")
    print(f"Binary Model ROC AUC: {bin_roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_bin_test, y_bin_pred))
    
    # Extract Feature Importances from Binary Model
    classifier = binary_pipeline.named_steps['classifier']
    preprocessor_obj = binary_pipeline.named_steps['preprocessor']
    
    # Get feature names after one-hot encoding
    cat_encoder = preprocessor_obj.named_transformers_['cat']
    encoded_cat_features = list(cat_encoder.get_feature_names_out(categorical_features))
    feature_names = numeric_features + encoded_cat_features
    
    importances = classifier.feature_importances_
    feature_importance_dict = dict(zip(feature_names, [float(x) for x in importances]))
    
    # Sort feature importances
    sorted_importances = sorted(feature_importance_dict.items(), key=lambda item: item[1], reverse=True)
    print("\nFeature Importances (Binary Classifier):")
    for feat, imp in sorted_importances:
        print(f"  {feat}: {imp:.4f}")
        
    # 5. Train Multi-class Classifier (Predict Specific Failure Type)
    # We train it on all data, but balance the class weights because failures are minority classes
    print("\n--- Training Multi-class Classifier (Failure Mode Diagnostics) ---")
    
    multiclass_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            class_weight='balanced',
            max_depth=12,
            min_samples_split=5
        ))
    ])
    
    multiclass_pipeline.fit(X_train, y_mul_train)
    y_mul_pred = multiclass_pipeline.predict(X_test)
    
    # Evaluate Multi-class Classifier
    mul_accuracy = accuracy_score(y_mul_test, y_mul_pred)
    
    print(f"Multi-class Model Accuracy: {mul_accuracy:.4f}")
    print("\nMulti-class Classification Report:")
    print(classification_report(y_mul_test, y_mul_pred))
    
    # Generate Confusion Matrices for UI display
    bin_cm = confusion_matrix(y_bin_test, y_bin_pred).tolist()
    
    # Save the pipeline models
    models_dir = os.path.dirname(__file__)
    binary_model_path = os.path.join(models_dir, 'binary_model.joblib')
    multiclass_model_path = os.path.join(models_dir, 'multiclass_model.joblib')
    
    joblib.dump(binary_pipeline, binary_model_path)
    joblib.dump(multiclass_pipeline, multiclass_model_path)
    print(f"\nModels saved successfully:")
    print(f"  Binary Model: {binary_model_path}")
    print(f"  Multi-class Model: {multiclass_model_path}")
    
    # Save metrics JSON for Streamlit to read
    metrics = {
        'binary_metrics': {
            'accuracy': float(bin_accuracy),
            'f1_score': float(bin_f1),
            'roc_auc': float(bin_roc_auc),
            'confusion_matrix': bin_cm,
            'report': classification_report(y_bin_test, y_bin_pred, output_dict=True)
        },
        'multiclass_metrics': {
            'accuracy': float(mul_accuracy),
            'classes': multiclass_pipeline.named_steps['classifier'].classes_.tolist(),
            'report': classification_report(y_mul_test, y_mul_pred, output_dict=True)
        },
        'feature_importances': feature_importance_dict
    }
    
    metrics_path = os.path.join(models_dir, 'model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {metrics_path}")

if __name__ == "__main__":
    train_maintenance_models()
