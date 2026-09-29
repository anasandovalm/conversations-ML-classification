#from clients.supabase_client import supabase_client as supabase
#from datetime import datetime, timedelta
#from shopify_api import verify_webhook_signature
#from utils import prepare_row_data, get_effective_date
#from worker import process_order_queue, get_queue_status, reset_stuck_orders
from typing import Any
from supabaseclient import get_conversation_by_telefono
from fastapi import FastAPI, Request, HTTPException, Header
from pathlib import Path
from fastapi.responses import JSONResponse
from datetime import datetime
import joblib
import json
from openai import OpenAI
import os
import numpy as np
from drive_files_mgmt import download_base_files
from dotenv import load_dotenv  # used to load enviroments variables from a .env file
load_dotenv()  # this function searches for a .env file in the current folder or its parent directories


# OPENAI KEYS AND CONNECTIONS -> embeddings (LLM)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY)
CONTEXT_CAP = 15  # p75 of real transition distances across 2,193 classification points -- see prior analysis

print("downloading base files")
download_base_files()  # download the base files from Google Drive if they don't exist locally

# "waiter" -> track every URL my server responds to
app = FastAPI( # o Graph QL
    title="The Real Green model API",
    description="API para pronosticar la clasificación de una conversación",
    version="1.0.0"
)


# load the top model & embedding information

files_dir = Path("files")
retrain_metrics_path = files_dir / "top_models_latest_metrics.json"
#download_latest_models(RETRAIN_FOLDER_ID)
# retrain_metrics_path = files_dir / "top_models_latest_metrics.json"

if retrain_metrics_path.exists():

    # a retrain has ocurred -> use the current best pick from the latest cycle
    with open(retrain_metrics_path, "r") as f:
        retrain_metrics = json.load(f)

    best_key = max(retrain_metrics, key=lambda k: retrain_metrics[k]["CVmean_exec_weighted_f2"])
    EMBEDDING_KEY, MODEL_KEY = best_key.rsplit("_", 1)

    top_svd = joblib.load(files_dir / "top_svd_models_latest.pkl")
    top_trained_models = joblib.load(files_dir / "top_trained_models_latest.pkl")
else:
    # no retrain has occurred yet
    with open("top_embeddings_and_models.json", "r") as f:
        top_embeddings_and_models = json.load(f)
    top_embeddings = top_embeddings_and_models["top_embeddings"]
    top_models = top_embeddings_and_models["top_models"]

    EMBEDDING_KEY = top_embeddings[0]  # var85_1024 -> var80_1536
    MODEL_KEY = top_models[0]  # LR -> LR

    top_svd = joblib.load("top_svd.pkl")
    top_trained_models = joblib.load("top_trained_models.pkl")



ORIGINAL_DIM = int(EMBEDDING_KEY.split("_")[-1]) # 1024

le = joblib.load("label_encoder.pkl")


model = top_trained_models[f"{EMBEDDING_KEY}_{MODEL_KEY}"]
svd = top_svd[EMBEDDING_KEY]


@app.get("/") # -> to run this function everytime someone visits the root URL using a GET request
async def root():
    """Endpoint de health check"""
    return {
        "status": "ok", # simple health check
        "service": "The Real Green Sync API",
        "version": "1.0.0"
        #"timestamp": datetime.now().isoformat()
    }


@app.get("/health")
async def health_check():
    """Health check detallado"""
    try:
        #table('orders_processing_queue').select('count', count='exact').limit(1).execute()

        return {
            "status": "healthy", # always reports "healthy"
            #"supabase": "connected",
            #"timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return JSONResponse(
            status_code=503, # error -> "service unavailable"
            content={
                "status": "unhealthy",
                "error": str(e)
                #"timestamp": datetime.now().isoformat()
            }
        )

# function that predicts the 'state_next' for the incoming message
def predict_state_next(message: str, telefono: str):
    conversation = get_conversation_by_telefono(telefono)  # same query from update_state_next.py
    conversation = conversation.sort_values("created_at").reset_index(drop=True)

    lines = [f"{'Usuario' if row.rol == 'user' else 'Asistente'}: {row.mensaje}"
             for _, row in conversation.tail(CONTEXT_CAP).iterrows()]
    context_text = "\n".join(lines)

    response = openai_client.embeddings.create(
        input=[context_text],
        model="text-embedding-3-small",
        dimensions=ORIGINAL_DIM,
    )

    embedded_message = np.array(response.data[0].embedding).reshape(1, -1) # embedded message
    # .reshape(1,-1) -> 1 sample, and infer the number of features automatically (-1)

    # reduce the embedded message with SVD (if necessary)
    if svd is not None:
        embedded_message = svd.transform(embedded_message) # SVD reduced message

    # apply the model to predict the 'state_next'
    encoded_prediction = model.predict(embedded_message)

    # decode the prediction
    predicted_label = le.inverse_transform(encoded_prediction)[0]

    # add a dictionary with the probabilities for each prediction
    y_probs = model.predict_proba(embedded_message)[0]
    prob_dict = {class_name: round(float(prob), 3) for class_name, prob in zip(le.classes_, y_probs)}
    y_prob = prob_dict[predicted_label]

    return predicted_label, y_prob, prob_dict



@app.post("/webhook/message") # app.post instead of app.get -> means this URL expects incoming data
# post requests carry a payload (bundle of data) along with them
async def webhook_order_created(request: Request):

    print(f"\n{'=' * 60}")
    print(f"📨 WEBHOOK RECIBIDO: {request}")
    #print(f"   Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 60}\n")

    try:
        body = await request.body() # grabs the raw data exactly as it arrived
        # the 'b' means they are raw bytes
        print(body)
        message_data = await request.json() # parses the 'b' raw bytes as JSON (standard format for data exchange)
        print(message_data)
        # "HTTP 200 OK" in the log means the server request was successful

        message = message_data["mensaje"]
        telefono = message_data["telefono"]
        predicted_label, y_prob, prob_dict = predict_state_next(message, telefono)
        print(f"\nPredicted 'state_next': {predicted_label} with probability': {y_prob}")
        print(f"\nProbabilities dictionary': {prob_dict}")

        # save every payload permanently, with a timestamp and the request headers
        with open("webhook_payloads.jsonl", "a") as f:
            f.write(json.dumps({
                "received_at": datetime.now().isoformat(),
                "headers": dict(request.headers),
                "payload": message_data,
                "predicted_estado": predicted_label,
                "prob_dict": prob_dict,
            }) + "\n")

    except Exception as e:
        print(f"Error: {e}")
        return {
            "status": "error", # if anything goes wrong while parsing the incoming data ('b')
            "error": str(e)
        }

    return {
            "status": "received",
            "state_next": predicted_label,
            "telephone": telefono,
            # crear tabla de probabilidades supabase
            # "order_id": order_id,
            # "order_number": order_number,
            # "next_processing": (datetime.now() + timedelta(minutes=4)).isoformat()
    }



if __name__ == "__main__":
    import uvicorn # underlying server software FastAPI relies on
    uvicorn.run(app, host="0.0.0.0", port=8001)
    # host="0.0.0.0" -> accept connections from any address