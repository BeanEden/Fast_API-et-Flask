import pandas as pd
import numpy as np
import uuid
import joblib
import os
import datetime
from typing import Dict, Any, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import learning_curve
import plotly.express as px
import plotly.graph_objects as go
import json

from app.services.dataset_service import DatasetService

# Répertoire de sauvegarde des modèles
MODEL_DIR = os.path.join("app", "models", "artifacts")
os.makedirs(MODEL_DIR, exist_ok=True)

# Cache en mémoire des métadonnées des modèles (pour éviter de recharger le fichier à chaque "get metrics")
# Clé: model_id, Valeur: Dict
MODEL_METADATA: Dict[str, Any] = {}

class MlService:
    @staticmethod
    def _create_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
        """
        Crée un pipeline de prétraitement scikit-learn standard.
        """
        # Pipeline numérique : Imputation (Moyenne) -> Scaling
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        
        # Pipeline catégoriel : Imputation (Constant) -> OneHot
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
            
        return preprocessor

    @staticmethod
    def train_model(dataset_id: str, target_col: str, model_type: str, test_size: float, seed: int) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """
        Entraîne un modèle supervisé (LogReg ou RF).
        Retourne: model_id, result_dict, metadata_dict, artifacts
        """
        df = DatasetService.get_dataset(dataset_id)
        
        if target_col not in df.columns:
            raise ValueError(f"Colonne cible '{target_col}' absente du dataset.")
            
        # Séparation Features / Target
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Identification des types de colonnes
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Split Train/Test
        # Justification : Essentiel pour évaluer la généralisation du modèle
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        
        # Choix du modèle (Baseline vs Avancé)
        if model_type == "logreg":
            # Justification : Modèle simple, interprétable, bonne baseline
            clf = LogisticRegression(random_state=seed, max_iter=1000)
        elif model_type == "rf":
            # Justification : Modèle robuste, gère bien les non-linéarités et interactions
            clf = RandomForestClassifier(random_state=seed, n_estimators=100)
        else:
            raise ValueError(f"Type de modèle '{model_type}' non supporté.")
            
        # Création du pipeline
        # Le Preprocessor est inclus dans le pipeline -> Reproductibilité garantie en prod
        preprocessor = MlService._create_preprocessor(numeric_features, categorical_features)
        
        # Pipeline complet : Preprocessing + Classifier
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', clf)])
                                   
        # Entraînement
        pipeline.fit(X_train, y_train)
        
        # Évaluation (sur le test set)
        y_pred = pipeline.predict(X_test)
        
        # Gestion des probabilités selon le modèle
        try:
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            try:
                auc = roc_auc_score(y_test, y_proba)
            except ValueError:
                auc = None # Cas où une seule classe présente dans y_test
        except (AttributeError, ValueError):
            y_proba = None
            auc = None
        
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "auc": float(auc) if auc is not None else None,
            "classification_report": classification_report(y_test, y_pred, output_dict=True)
        }
        
        # --- Génération des Artefacts (Graphiques) ---
        artifacts = {}
        try:
            # 1. Matrice de Confusion
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(cm, text_auto=True, 
                               labels=dict(x="Predicted", y="True", color="Count"),
                               x=['0', '1'], y=['0', '1'],
                               title="Matrice de Confusion")
            artifacts["confusion_matrix"] = json.loads(fig_cm.to_json())
            
            # 2. Courbes d'apprentissage (Learning Curves)
            # Attention : c'est coûteux, on réduit le CV et les points
            train_sizes, train_scores, test_scores = learning_curve(
                pipeline, X, y, cv=3, scoring='accuracy', n_jobs=-1,
                train_sizes=np.linspace(0.1, 1.0, 5), random_state=seed
            )
            train_mean = np.mean(train_scores, axis=1)
            test_mean = np.mean(test_scores, axis=1)
            
            fig_lc = go.Figure()
            fig_lc.add_trace(go.Scatter(x=train_sizes, y=train_mean, mode='lines+markers', name='Train Accuracy'))
            fig_lc.add_trace(go.Scatter(x=train_sizes, y=test_mean, mode='lines+markers', name='Validation Accuracy'))
            fig_lc.update_layout(title='Courbes d\'apprentissage (Learning Curves)',
                                 xaxis_title='Taille du dataset d\'entraînement',
                                 yaxis_title='Accuracy')
            artifacts["learning_curve"] = json.loads(fig_lc.to_json())
            
            # 3. Model Specific Plots
            if model_type == 'logreg':
                # Coefficients (Feature Importance for LR)
                # On doit récupérer les noms de features post-preprocessing
                try:
                    feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
                    coefs = pipeline.named_steps['classifier'].coef_[0]
                    
                    df_coef = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefs})
                    df_coef['Abs_Coef'] = df_coef['Coefficient'].abs()
                    df_coef = df_coef.sort_values(by='Abs_Coef', ascending=False).head(15)
                    
                    fig_coef = px.bar(df_coef, x='Coefficient', y='Feature', orientation='h',
                                      title='Régression Logistique : Top 15 Coefficients',
                                      color='Coefficient', color_continuous_scale='RdBu')
                    artifacts["coefficients"] = json.loads(fig_coef.to_json())
                except:
                    pass # Skip if feature retrieval fails
                    
        except Exception as e:
            print(f"Erreur génération artefacts: {e}")
            # On ne bloque pas le retour, on aura juste moins de graphs
        
        # Sauvegarde disque
        model_id = str(uuid.uuid4())
        model_path = os.path.join(MODEL_DIR, f"{model_id}.joblib")
        joblib.dump(pipeline, model_path)
        
        # Création métadonnées
        metadata = {
            "model_id": model_id,
            "type": model_type,
            "created_at": datetime.datetime.now().isoformat(),
            "metrics": metrics,
            "parameters": {
                "test_size": test_size,
                "seed": seed,
                "target": target_col
            },
            "features_in": numeric_features + categorical_features
        }
        MODEL_METADATA[model_id] = metadata
        
        result_summary = {
            "metrics_test": metrics,
            "features_count": len(numeric_features + categorical_features),
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
        
        return model_id, result_summary, metadata, artifacts

    @staticmethod
    def get_metrics(model_id: str) -> Dict[str, Any]:
        """
        Retourne les métriques stockées en mémoire.
        """
        if model_id not in MODEL_METADATA:
            raise KeyError(f"Modèle {model_id} non trouvé en mémoire.")
        return MODEL_METADATA[model_id]["metrics"]

    @staticmethod
    def get_model_info(model_id: str) -> Dict[str, Any]:
        """
        Retourne les métadonnées complètes du modèle.
        """
        if model_id not in MODEL_METADATA:
            raise KeyError(f"Modèle {model_id} non trouvé en mémoire.")
        return MODEL_METADATA[model_id]

    @staticmethod
    def predict(model_id: str, input_data: list) -> list:
        """
        Charge le modèle et prédit sur de nouvelles données.
        """
        model_path = os.path.join(MODEL_DIR, f"{model_id}.joblib")
        if not os.path.exists(model_path):
             raise FileNotFoundError(f"Fichier modèle {model_id} introuvable.")
             
        pipeline = joblib.load(model_path)
        
        # Conversion en DataFrame (le pipeline attend un DataFrame avec des noms de colonnes)
        df_new = pd.DataFrame(input_data)
        
        preds = pipeline.predict(df_new)
        
        try:
            probas = pipeline.predict_proba(df_new)[:, 1]
        except (AttributeError, ValueError):
            probas = [None] * len(preds)
            
        results = []
        for p, prob in zip(preds, probas):
            res = {"prediction": int(p)}
            if prob is not None:
                res["probability"] = float(prob)
            results.append(res)
            
        return results
