import pandas as pd
import numpy as np
import uuid
import joblib
import os
import datetime
from typing import Dict, Any, Tuple, Optional, List
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.inspection import permutation_importance
import plotly.express as px
import plotly.graph_objects as go
import json

from app.services.dataset_service import DatasetService
from app.services.ml_service import MlService, MODEL_DIR, MODEL_METADATA

class MlAdvancedService:
    
    @staticmethod
    def _create_hyperparameter_grid(model_type: str, search_type: str) -> Dict[str, Any]:
        """
        Définit la grille de recherche d'hyperparamètres selon le modèle.
        """
        # grid vs random : pour grid on donne une liste, pour random on peut donner des distributions (mais grid simple ici)
        if model_type == "logreg":
            param_grid = {
                'classifier__C': [0.1, 1.0, 10.0],
                'classifier__solver': ['liblinear', 'lbfgs']
            }
            if search_type == "random":
                 # Exemple d'enrichissement pour random
                 param_grid['classifier__max_iter'] = [100, 200, 500]
                 
        elif model_type == "rf":
            param_grid = {
                'classifier__n_estimators': [50, 100, 200],
                'classifier__max_depth': [None, 10, 20],
                'classifier__min_samples_split': [2, 5]
            }
        else:
            raise ValueError(f"Type de modèle {model_type} non supporté pour le tuning.")
            
        return param_grid

    @staticmethod
    def tune_model(dataset_id: str, target_col: str, model_type: str, search_type: str, cv: int, seed: int) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """
        Optimise les hyperparamètres via Validation Croisée.
        Retourne: model_id, result_summary, metadata, artifacts
        """
        df = DatasetService.get_dataset(dataset_id)
        
        if target_col not in df.columns:
            raise ValueError(f"Colonne cible '{target_col}' absente du dataset.")
            
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

        # Split Train/Test pour évaluation finale (nouveau)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
        
        # Pipeline de base (preprocessor + classifier générique)
        # On instancie un classifieur "dummy" qui sera remplacé par le tuning
        if model_type == "logreg":
            clf = LogisticRegression(random_state=seed, max_iter=1000)
        elif model_type == "rf":
             clf = RandomForestClassifier(random_state=seed)
        
        preprocessor = MlService._create_preprocessor(numeric_features, categorical_features)
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])
        
        # Grille de recherche
        param_grid = MlAdvancedService._create_hyperparameter_grid(model_type, search_type)
        
        # Stratégie de recherche
        if search_type == "grid":
            # Justification : GridSearch explore toutes les combinaisons, idéal quand l'espace est petit
            search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1', n_jobs=-1, return_train_score=False)
        elif search_type == "random":
            # Justification : RandomSearch est plus efficace quand l'espace est grand
            search = RandomizedSearchCV(pipeline, param_grid, n_iter=10, cv=cv, scoring='f1', n_jobs=-1, random_state=seed)
        else:
             raise ValueError(f"Type de recherche {search_type} non supporté.")
             
        # Lancement du tuning sur TRAIN
        search.fit(X_train, y_train)
        
        # Meilleur modèle
        best_pipeline = search.best_estimator_

        # Evaluation sur TEST (Held-out)
        y_pred = best_pipeline.predict(X_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "classification_report": classification_report(y_test, y_pred, output_dict=True)
        }
        
        # Résumé des résultats (Top 5)
        results_df = pd.DataFrame(search.cv_results_)
        cols_to_keep = ['params', 'mean_test_score', 'std_test_score', 'rank_test_score']
        top_results = results_df[cols_to_keep].sort_values('rank_test_score').head(5).to_dict(orient='records')
        
        # Sauvegarde
        model_id = str(uuid.uuid4())
        model_path = os.path.join(MODEL_DIR, f"{model_id}.joblib")
        joblib.dump(best_pipeline, model_path)
        
        # Métadonnées
        metadata = {
            "model_id": model_id,
            "type": model_type,
            "tuning": search_type,
            "best_params": search.best_params_,
            "best_score_cv": float(search.best_score_),
            "metrics_test": metrics,
            "features_in": numeric_features + categorical_features,
            "dataset_id": dataset_id,
            "target": target_col, # Important pour permutation importance
             "created_at": datetime.datetime.now().isoformat()
        }
        MODEL_METADATA[model_id] = metadata

        # --- Artifacts ---
        artifacts = {}
        try:
             # 1. Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(cm, text_auto=True, 
                               labels=dict(x="Predicted", y="True", color="Count"),
                               x=['0', '1'], y=['0', '1'],
                               title="Matrice de Confusion (Test Set)")
            artifacts["confusion_matrix"] = json.loads(fig_cm.to_json())

            # 2. Learning Curve (sur le best model)
            from sklearn.model_selection import learning_curve # Import local if not global
            train_sizes, train_scores, test_scores = learning_curve(
                best_pipeline, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1,
                train_sizes=np.linspace(0.1, 1.0, 5), random_state=seed
            )
            train_mean = np.mean(train_scores, axis=1)
            test_mean = np.mean(test_scores, axis=1)
            
            fig_lc = go.Figure()
            fig_lc.add_trace(go.Scatter(x=train_sizes, y=train_mean, mode='lines+markers', name='Train Accuracy'))
            fig_lc.add_trace(go.Scatter(x=train_sizes, y=test_mean, mode='lines+markers', name='Val Accuracy (CV)'))
            fig_lc.update_layout(title='Courbes d\'apprentissage (Best Model)',
                                 xaxis_title='Taille du dataset d\'entraînement',
                                 yaxis_title='Accuracy')
            artifacts["learning_curve"] = json.loads(fig_lc.to_json())

            # 3. Feature Importance
            # We reuse the method we have.
            # Need to reload model or use existing pipe.
            # Reuse logic from get_feature_importance but applied here directly
            
            imps = MlAdvancedService.get_feature_importance(model_id)
            if imps:
                df_imp = pd.DataFrame(imps)
                # handle logreg vs rf columns
                y_col = 'coefficient' if 'coefficient' in df_imp.columns else 'importance'
                title = f"Top Features ({model_type})"
                
                fig_imp = px.bar(df_imp.head(15), x='importance', y='feature', orientation='h',
                                 title=title, color='importance')
                # If logreg with signs
                if 'coefficient' in df_imp.columns:
                     fig_imp = px.bar(df_imp.head(15), x='coefficient', y='feature', orientation='h',
                                 title=title, color='coefficient', color_continuous_scale='RdBu')
                
                artifacts["feature_importance"] = json.loads(fig_imp.to_json())

        except Exception as e:
            print(f"Error artifacts ml2: {e}")
        
        result_summary = {
            "best_params": search.best_params_,
            "best_f1_cv": float(search.best_score_),
            "metrics_test": metrics,
            "cv_results_top5": top_results
        }
        
        return model_id, result_summary, metadata, artifacts

    @staticmethod
    def get_feature_importance(model_id: str) -> List[Dict[str, Any]]:
        """
        Extrait l'importance des features (intrinsèque au modèle).
        """
        info = MlService.get_model_info(model_id)
        model_pipeline = joblib.load(os.path.join(MODEL_DIR, f"{model_id}.joblib"))
        
        classifier = model_pipeline.named_steps['classifier']
        preprocessor = model_pipeline.named_steps['preprocessor']
        
        # Récupération des noms de features après preprocessing (OneHot augmente le nombre)
        # Justification : Pour interpréter, il faut mapper les importances aux noms réels
        try:
             # Scikit-learn >= 1.0
             feature_names = preprocessor.get_feature_names_out()
        except AttributeError:
             # Fallback simple
             feature_names = [f"feat_{i}" for i in range(100)] # Hack si version trop vieille
             
        importances = []
        
        if info['type'] == 'rf':
            # Random Forest : Feature Importances (MDI)
            raw_importances = classifier.feature_importances_
            for name, imp in zip(feature_names, raw_importances):
                importances.append({"feature": name, "importance": float(imp)})
            # Tri décroissant
            importances.sort(key=lambda x: x['importance'], reverse=True)
            
        elif info['type'] == 'logreg':
            # Logistic Regression : Coefficients
            # On prend la valeur absolue pour "l'importance" globale
            raw_coefs = classifier.coef_[0]
            for name, coef in zip(feature_names, raw_coefs):
                importances.append({"feature": name, "importance": float(abs(coef)), "coefficient": float(coef)})
            importances.sort(key=lambda x: x['importance'], reverse=True)
            
        return importances[:20] # Top 20

    @staticmethod
    def get_permutation_importance(model_id: str, n_repeats: int) -> List[Dict[str, Any]]:
        """
        Calcule l'importance par permutation (Modèle-Agnostique).
        Nécessite le dataset original.
        """
        info = MlService.get_model_info(model_id)
        dataset_id = info.get('dataset_id')
        target_col = info.get('target', 'target') # Fallback default
        
        if not dataset_id:
             raise ValueError("Dataset ID introuvable dans les métadonnées du modèle.")
             
        df = DatasetService.get_dataset(dataset_id)
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        model_pipeline = joblib.load(os.path.join(MODEL_DIR, f"{model_id}.joblib"))
        
        # Justification : Permutation Importance mesure la baisse de performance quand on mélange une feature.
        # C'est plus fiable que les importances natives pour les modèles non-linéaires complexes.
        r = permutation_importance(model_pipeline, X, y, n_repeats=n_repeats, random_state=42, n_jobs=-1)
        
        importances = []
        for i in r.importances_mean.argsort()[::-1]:
             if r.importances_mean[i] - 2 * r.importances_std[i] > 0: # Ne garder que les significatifs
                 importances.append({
                     "feature": X.columns[i],
                     "importance_mean": float(r.importances_mean[i]),
                     "importance_std": float(r.importances_std[i])
                 })
                 
        return importances

    @staticmethod
    def explain_instance(model_id: str, instance_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Explication locale d'une prédiction.
        RF: Utilise treeinterpreter non disponible en std, donc approximation simple.
        LogReg: Contribution = Coef * Valeur (après scaling).
        """
        info = MlService.get_model_info(model_id)
        model_pipeline = joblib.load(os.path.join(MODEL_DIR, f"{model_id}.joblib"))
        
        # Prédiction brute
        df_instance = pd.DataFrame([instance_data])
        pred = model_pipeline.predict(df_instance)[0]
        proba = model_pipeline.predict_proba(df_instance)[0][1]
        
        explanation = {}
        
        if info['type'] == 'logreg':
            # Pour LogReg, on peut décomposer la décision linéaire
            classifier = model_pipeline.named_steps['classifier']
            preprocessor = model_pipeline.named_steps['preprocessor']
            
            # On transforme l'instance pour avoir les valeurs scalées/encodées
            X_trans = preprocessor.transform(df_instance)
            feature_names = preprocessor.get_feature_names_out()
            
            # Contribution = X_trans * Coef
            # Note: X_trans est sparse matrix souvent
            try:
                X_arr = X_trans.toarray()[0]
            except:
                X_arr = X_trans[0]
                
            contributions = X_arr * classifier.coef_[0]
            
            # Liste triée
            contr_list = []
            for name, val in zip(feature_names, contributions):
                contr_list.append({"feature": name, "contribution": float(val)})
            
            # On trie par impact absolu, mais on garde le signe pour dire "pousse vers 1" ou "vers 0"
            contr_list.sort(key=lambda x: abs(x['contribution']), reverse=True)
            
            explanation = {
                "base_value": float(classifier.intercept_[0]),
                "top_contributors": contr_list[:10],
                "prediction": int(pred),
                "probability": float(proba)
            }
            
        elif info['type'] == 'rf':
            # Pour RF, explication locale plus complexe sans SHAP/LIME.
            # Fallback a une "Explication" structurelle : on retourne les stats de l'instance vs les stats globales
            # Ou simplement "Non disponible (nécessite SHAP)"
            explanation = {
                "note": "Explication locale par décomposition exacte non disponible pour RF sans librairie tierce (SHAP).",
                "prediction": int(pred),
                "probability": float(proba),
                "top_contributors": [] # Empty list to avoid template error if loop exists
            }
            
        return explanation
