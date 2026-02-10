import requests
import json

# Attention : Votre serveur tourne sur le port 8001 d'après les logs
API_URL = "http://127.0.0.1:8001"

def print_json(data):
    print(json.dumps(data, indent=2))

def call_api(method, endpoint, payload=None):
    url = f"{API_URL}{endpoint}"
    try:
        if method == "POST":
            response = requests.post(url, json=payload)
        else:
            response = requests.get(url)
        
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Erreur API : {e}")
        if response.text:
            print(f"Détail : {response.text}")
        return None

# --- Pré-requis : Générer le dataset EDA ---
print("--- Pré-requis : Génération Dataset ---")
payload_gen_eda = {
    "params": {
        "phase": "eda",
        "n": 200
    }
}
resp_gen_eda = call_api("POST", "/dataset/generate", payload_gen_eda)
if resp_gen_eda:
    dataset_id_eda = resp_gen_eda['meta']['dataset_id']
    print(f"Dataset ID (EDA): {dataset_id_eda}")

    # --- Votre Code snippet ---
    print("\n--- Exécution du Snippet ---")
    payload_summary = {
        "meta": {"dataset_id": dataset_id_eda}
    }
    resp_summary = call_api("POST", "/eda/summary", payload_summary)
    
    if resp_summary:
        print("Statistiques descriptives (Income) :")
        print_json(resp_summary['result']['numerical_stats'].get('income'))
