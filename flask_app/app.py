import os
import requests
import json
from flask import Flask, render_template, request, redirect, url_for, flash

app = Flask(__name__)
app.secret_key = "secret_key_for_flash_messages"

# URL de l'API FastAPI (valeur par défaut pour local, override via env pour Docker)
API_BASE_URL = os.environ.get("API_BACKEND_URL", "http://127.0.0.1:8000")

def call_api(method, endpoint, payload=None):
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == "POST":
            response = requests.post(url, json=payload)
        else:
            response = requests.get(url)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error calling API {url}: {e}")
        return None

@app.route("/")
def index():
    return render_template("index.html")

# --- TP1 : Clean ---
@app.route("/clean", methods=["GET", "POST"])
def clean():
    dataset_id = request.args.get("dataset_id")
    cleaner_id = request.args.get("cleaner_id")
    result = None
    report = None

    if request.method == "POST":
        action = request.form.get("action")
        
        if action == "generate":
            resp = call_api("POST", "/dataset/generate", {"params": {"phase": "clean", "n": 50}})
            if resp:
                dataset_id = resp["meta"]["dataset_id"]
                flash(f"Dataset generated: {dataset_id}", "success")
                return redirect(url_for("clean", dataset_id=dataset_id))
        
        elif action == "fit":
            dataset_id = request.form.get("dataset_id")
            resp = call_api("POST", "/clean/fit", {
                "meta": {"dataset_id": dataset_id},
                "params": {"impute_strategy": "mean", "outlier_strategy": "clip", "categorical_strategy": "one_hot"}
            })
            if resp:
                cleaner_id = resp["meta"]["cleaner_id"]
                report = resp["report"]
                flash(f"Cleaner trained: {cleaner_id}", "success")
                return redirect(url_for("clean", dataset_id=dataset_id, cleaner_id=cleaner_id))

        elif action == "transform":
            dataset_id = request.form.get("dataset_id")
            cleaner_id = request.form.get("cleaner_id")
            resp = call_api("POST", "/clean/transform", {
                "meta": {"dataset_id": dataset_id, "cleaner_id": cleaner_id}
            })
            if resp:
                result = resp["result"]["processed_data"]
                report = resp["report"]

    return render_template("clean.html", dataset_id=dataset_id, cleaner_id=cleaner_id, result=result, report=report)

# --- TP2 : EDA ---
@app.route("/eda", methods=["GET", "POST"])
def eda():
    dataset_id = request.args.get("dataset_id")
    selected_column = request.args.get("column_name", "income") # Default to income
    plot_type = request.args.get("plot_type", "histogram")
    summary = None
    plots = None
    columns = []

    if request.method == "POST":
        action = request.form.get("action")
        
        if action == "generate":
            resp = call_api("POST", "/dataset/generate", {"params": {"phase": "eda", "n": 200}})
            if resp:
                dataset_id = resp["meta"]["dataset_id"]
                flash(f"EDA Dataset generated: {dataset_id}", "success")
                return redirect(url_for("eda", dataset_id=dataset_id))
        
        elif action == "analyze":
            dataset_id = request.form.get("dataset_id")
            selected_column = request.form.get("column_name", "income")
            plot_type = request.form.get("plot_type", "histogram")
            
            # Summary (Get all then filter)
            resp_sum = call_api("POST", "/eda/summary", {"meta": {"dataset_id": dataset_id}})
            if resp_sum and "result" in resp_sum:
                full_summary = resp_sum["result"]
                # Try to find stats for selected column in numerical_stats or root
                if "numerical_stats" in full_summary:
                    # List all available numeric columns for the dropdown
                    columns = list(full_summary["numerical_stats"].keys())
                    summary = full_summary["numerical_stats"].get(selected_column)
                else:
                    columns = list(full_summary.keys())
                    summary = full_summary.get(selected_column)

            # Plots
            params = {}
            if plot_type == "histogram":
                params["histogram_vars"] = [selected_column]
            elif plot_type == "boxplot":
                params["boxplot_vars"] = [selected_column]
            elif plot_type == "barplot":
                params["barplot_vars"] = [selected_column]
            
            resp_plots = call_api("POST", "/eda/plots", {
                "meta": {"dataset_id": dataset_id},
                "params": params
            })
            if resp_plots:
                plots = resp_plots["artifacts"]
    
    # If dataset_id is present but columns list is empty (e.g. GET request or after generate), load summary to get columns
    if dataset_id and not columns:
         resp_sum = call_api("POST", "/eda/summary", {"meta": {"dataset_id": dataset_id}})
         if resp_sum and "result" in resp_sum:
            full_summary = resp_sum["result"]
            if "numerical_stats" in full_summary:
                columns = list(full_summary["numerical_stats"].keys())
            else:
                columns = list(full_summary.keys())

    return render_template("eda.html", dataset_id=dataset_id, summary=summary, plots=plots, selected_column=selected_column, columns=columns, plot_type=plot_type)

# --- TP3 : MV ---
@app.route("/mv", methods=["GET", "POST"])
def mv():
    dataset_id = request.args.get("dataset_id")
    pca_result = None
    kmeans_result = None

    if request.method == "POST":
        action = request.form.get("action")
        
        if action == "generate":
            resp = call_api("POST", "/dataset/generate", {"params": {"phase": "mv", "n": 300}})
            if resp:
                dataset_id = resp["meta"]["dataset_id"]
                flash(f"MV Dataset generated: {dataset_id}", "success")
                return redirect(url_for("mv", dataset_id=dataset_id))

        elif action == "pca":
            dataset_id = request.form.get("dataset_id")
            resp = call_api("POST", "/mv/pca/fit_transform", {
                "meta": {"dataset_id": dataset_id},
                "params": {"n_components": 2}
            })
            if resp:
                pca_result = resp["result"]
        
        elif action == "kmeans":
            dataset_id = request.form.get("dataset_id")
            resp = call_api("POST", "/mv/cluster/kmeans", {
                "meta": {"dataset_id": dataset_id},
                "params": {"k": 3}
            })
            if resp:
                kmeans_result = resp["result"]

    return render_template("mv.html", dataset_id=dataset_id, pca_result=pca_result, kmeans_result=kmeans_result)

# --- TP4 : ML ---
@app.route("/ml", methods=["GET", "POST"])
def ml():
    dataset_id = request.args.get("dataset_id")
    model_id = request.args.get("model_id")
    metrics = None
    prediction = None
    artifacts = None
    example_data = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "generate":
            resp = call_api("POST", "/dataset/generate", {"params": {"phase": "ml", "n": 500}})
            if resp:
                dataset_id = resp["meta"]["dataset_id"]
                flash(f"ML Dataset generated: {dataset_id}", "success")
                return redirect(url_for("ml", dataset_id=dataset_id))

        elif action == "train":
            dataset_id = request.form.get("dataset_id")
            model_type = request.form.get("model_type", "rf")
            resp = call_api("POST", "/ml/train", {
                "meta": {"dataset_id": dataset_id},
                "params": {"target_col": "target", "model_type": model_type}
            })
            if resp:
                model_id = resp["meta"]["model_id"]
                metrics = resp["result"]["metrics_test"]
                artifacts = resp.get("artifacts")
                flash(f"Model trained: {model_id}", "success")
                return render_template("ml.html", dataset_id=dataset_id, model_id=model_id, metrics=metrics, prediction=prediction, artifacts=artifacts)
        
        elif action == "predict":
            model_id = request.form.get("model_id")
            # Dummy data
            data = [{"x1": 0.5, "x2": 5.0, "x3": 0.2, "x4": 100, "x5": 0.5, "x6": 50, "segment": "A"}]
            example_data = data
            resp = call_api("POST", "/ml/predict", {
                "meta": {"model_id": model_id},
                "data": data
            })
            if resp:
                prediction = resp["result"]

    # Load metrics if model_id exists but metrics not loaded (e.g. redirect)
    if model_id and not metrics:
         resp = call_api("GET", f"/ml/metrics/{model_id}")
         if resp:
             metrics = resp["result"]

    return render_template("ml.html", dataset_id=dataset_id, model_id=model_id, metrics=metrics, prediction=prediction, artifacts=artifacts, example_data=example_data)

# --- TP5 : ML2 (Advanced) ---
@app.route("/ml2", methods=["GET", "POST"])
def ml2():
    dataset_id = request.args.get("dataset_id")
    model_id = request.args.get("model_id")
    best_params = None
    explanation = None
    artifacts = None
    example_data = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "generate":
            resp = call_api("POST", "/dataset/generate", {"params": {"phase": "ml", "n": 500}})
            if resp:
                dataset_id = resp["meta"]["dataset_id"]
                flash(f"Dataset generated (reused from ML): {dataset_id}", "success")
                return redirect(url_for("ml2", dataset_id=dataset_id))

        elif action == "tune":
            dataset_id = request.form.get("dataset_id")
            resp = call_api("POST", "/ml2/tune", {
                "meta": {"dataset_id": dataset_id},
                "params": {"model_type": "rf", "search_type": "grid", "cv": 3, "target_col": "target"}
            })
            if resp:
                model_id = resp["meta"]["model_id"]
                best_params = resp["result"]["best_params"]
                artifacts = resp.get("artifacts")
                # metrics extraction logic (optional)
                flash(f"Model Tuned: {model_id}", "success")
                return render_template("ml2.html", dataset_id=dataset_id, model_id=model_id, best_params=best_params, explanation=explanation, artifacts=artifacts, metrics=resp["result"].get("metrics_test"))
        
        elif action == "explain":
            model_id = request.form.get("model_id")
            # Dummy instance
            data = {"x1": 2.5, "x2": 1.0, "x3": 2.0, "x4": 100, "x5": 0.1, "x6": 10, "segment": "A"}
            example_data = data
            resp = call_api("POST", "/ml2/explain-instance", {
                "meta": {"model_id": model_id},
                "data": data
            })
            if resp:
                explanation = resp["result"]

    return render_template("ml2.html", dataset_id=dataset_id, model_id=model_id, best_params=best_params, explanation=explanation, artifacts=artifacts, example_data=example_data)

# --- Pipeline Global (Orchestrateur) ---
@app.route("/pipeline", methods=["GET", "POST"])
def pipeline():
    dataset_id = request.args.get("dataset_id")
    cleaner_id = request.args.get("cleaner_id")
    model_id = request.args.get("model_id")
    
    # Flags/Results to display
    eda_done = request.args.get("eda_done")
    mv_done = request.args.get("mv_done")
    ml_metrics = request.args.get("ml_metrics") # Simple string passing for demo
    
    if request.method == "POST":
        # Restore state from FORM (hidden inputs) because URL args are lost in POST action
        dataset_id = request.form.get("dataset_id")
        cleaner_id = request.form.get("cleaner_id") or None
        model_id = request.form.get("model_id") or None
        eda_done = request.form.get("eda_done") or None
        mv_done = request.form.get("mv_done") or None
        ml_metrics = request.form.get("ml_metrics") or None

        action = request.form.get("action")
        
        if action == "generate":
            phase = request.form.get("phase", "ml") # Default to most complex
            resp = call_api("POST", "/dataset/generate", {"params": {"phase": phase, "n": 500}})
            if resp:
                dataset_id = resp["meta"]["dataset_id"]
                flash(f"Dataset generated ({phase}): {dataset_id}", "success")
                return redirect(url_for("pipeline", dataset_id=dataset_id))

        elif action == "clean":
            # 1. Fit
            resp_fit = call_api("POST", "/clean/fit", {
                "meta": {"dataset_id": dataset_id},
                "params": {"impute_strategy": "mean", "outlier_strategy": "clip", "categorical_strategy": "one_hot"}
            })
            if resp_fit:
                cleaner_id = resp_fit["meta"]["cleaner_id"]
                # 2. Transform (update dataset in place conceptually or just verify it works)
                resp_trans = call_api("POST", "/clean/transform", {
                    "meta": {"dataset_id": dataset_id, "cleaner_id": cleaner_id}
                })
                
                # IMPORTANT: Get the new cleaned dataset ID
                if resp_trans and "result" in resp_trans and "dataset_id" in resp_trans["result"]:
                     dataset_id = resp_trans["result"]["dataset_id"]
                     
                flash(f"Cleaning Pipeline Executed. Active Dataset updated to Cleaned version: {dataset_id}", "success")
                return redirect(url_for("pipeline", dataset_id=dataset_id, cleaner_id=cleaner_id, model_id=model_id, eda_done=eda_done, mv_done=mv_done))

        elif action == "eda":
            # Just verify we can get a summary
            resp = call_api("POST", "/eda/summary", {"meta": {"dataset_id": dataset_id}})
            if resp:
                flash("EDA Analysis Completed (Summary Generated)", "success")
                return redirect(url_for("pipeline", dataset_id=dataset_id, cleaner_id=cleaner_id, model_id=model_id, eda_done="True", mv_done=mv_done))

        elif action == "mv":
            # Run PCA & KMeans
            call_api("POST", "/mv/pca/fit_transform", {
                "meta": {"dataset_id": dataset_id},
                "params": {"n_components": 2}
            })
            call_api("POST", "/mv/cluster/kmeans", {
                "meta": {"dataset_id": dataset_id},
                "params": {"k": 3}
            })
            flash("Unsupervised Learning (PCA + KMeans) Completed", "success")
            return redirect(url_for("pipeline", dataset_id=dataset_id, cleaner_id=cleaner_id, model_id=model_id, eda_done=eda_done, mv_done="True"))

        elif action == "ml":
            resp = call_api("POST", "/ml/train", {
                "meta": {"dataset_id": dataset_id},
                "params": {"target_col": "target", "model_type": "rf"}
            })
            if resp:
                model_id = resp["meta"]["model_id"]
                metrics = resp["result"]["metrics_test"]
                # Flatten metrics for URL or just pass success
                acc = metrics.get('accuracy', 0)
                flash(f"Model Trained (RF). Accuracy: {acc:.2f}", "success")
                return redirect(url_for("pipeline", dataset_id=dataset_id, cleaner_id=cleaner_id, model_id=model_id, eda_done=eda_done, mv_done=mv_done, ml_metrics=str(acc)))

    return render_template("pipeline.html", dataset_id=dataset_id, cleaner_id=cleaner_id, model_id=model_id, eda_done=eda_done, mv_done=mv_done, ml_metrics=ml_metrics)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
