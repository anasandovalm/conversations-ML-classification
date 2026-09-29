# importing this functions from supabaseclient.py to make sure the functions are in sync
from supabaseclient import get_required_messages_as_df, embed_messages_with_dim, plot_top_models_heatmap_for_retraining
from drive_files_mgmt import (
    sync_retrain_folder_to_drive, download_file, list_files_in_folder,
    DRIVE_FOLDER_ID, RETRAIN_FOLDER_ID, BASE_FILES,
)

from pathlib import Path # simplifies filesystem tasks that traditionally required the 'os' or 'os.path' modules
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime # to be able to work with dates and times directly
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, fbeta_score, matthews_corrcoef, recall_score,
    precision_score, average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

random_state = 42
MIN_DAYS_BETWEEN_RETRAINS = 3          # train each 3 days (at least), we'll keep it even with the cron job as 'safety net'
MIN_NEW_MESSAGES_TO_BOTHER = 50        # only train after 50+ new messages have arrived
REGRESSION_TOLERANCE = 0.03            # allow up to a 3-point drop before blocking promotion
CVSTD_WARNING_THRESHOLD = 0.02         # a much looser bar than REGRESSION_TOLERANCE -> for visibility, not blocking
FORCE_RETRAIN = False                  # set True for a one-off manual retrain, regardless of the 3-day/message-count gates

REQUIRED_MESSAGES_CSV_PATH = Path("required_messages.csv")
AUDIT_LOG_PATH = Path("audit_corrections_log.json")  # durable, append-only record of every manual correction ever made

with open(Path("CLASS_WEIGHTS.json"), "r") as f:
    CLASS_WEIGHTS = json.load(f)

METRICS_TO_GUARD = {
    "CVmean_exec_weighted_f2": "higher_is_better",
    "recall_executive_oof": "higher_is_better",
    "recall_tracking_oof": "higher_is_better",
    "executive_to_gral_rate": "lower_is_better",
    "tracking_to_gral_rate": "lower_is_better",
}



# function that determines if we should retrain based on:
# if there's a previous retrain recorded -> if not, it retrains
def should_retrain_first_time(state_path):

    # check if "retrain_state.json" exists in the 'files' folder
    if not state_path.exists():
        return True # retrains as there's no previous run

    return False

# function that determines if we should retrain based on:
# if at least 3 days have happened since the last retrain
def should_retrain_days_elapsed(state_path):

    with open(state_path, "r") as f:
        state = json.load(f) # open the "retrain_state.json" and save it to the local variable 'state'

    last_run = datetime.fromisoformat(state['last_run'])
    days_elapsed = (datetime.now() - last_run).days # number of days between the last run and now

    if days_elapsed < MIN_DAYS_BETWEEN_RETRAINS: # doesn't retrain if the last time of re-training was less than 3 days ago
        return False, days_elapsed
    else:
        return True, days_elapsed


# function that determines if the top 3 models should be retrained or not based on:
# if at least 50 new messages have arrived since the last retrain
def should_retrain_new_messages_amount(state_path, current_message_count):

    with open(state_path, "r") as f:
        state = json.load(f) # open the "retrain_state.json" and save it to the local variable 'state'

    new_messages = current_message_count - state["message_count"] # number of new messages since the last run

    if new_messages < MIN_NEW_MESSAGES_TO_BOTHER: # doesn't train if there aren't at least 50+ new messages
        return False, new_messages
    else:
        return True, new_messages

def download_current_state_from_drive():
    try:
        drive_base_files = list_files_in_folder(folder_id=DRIVE_FOLDER_ID)
    except RuntimeError as e:
        raise RuntimeError(f"Could not check Drive base files folder -> aborting before touching any local state: {e}") from e

    base_files_by_name = {f["name"]: f for f in drive_base_files}

    files_to_fetch = BASE_FILES + [str(AUDIT_LOG_PATH)]
    for filename in files_to_fetch:
        if filename in base_files_by_name:
            download_file(base_files_by_name[filename]["id"], filename)
            print(f"Downloaded {filename} from Drive")
        else:
            print(f"{filename} not found on Drive -> using local copy if it exists")

    retrain_files_dir = Path("retrain_files")
    retrain_files_dir.mkdir(exist_ok=True)

    try:
        drive_retrain_files = list_files_in_folder(folder_id=RETRAIN_FOLDER_ID)
    except RuntimeError as e:
        raise RuntimeError(f"Could not check Drive retrain_files folder -> aborting before touching any local state: {e}") from e

    retrain_files_by_name = {f["name"]: f for f in drive_retrain_files}

    latest_filenames = ["retrain_state.json", "top_models_latest_metrics.json",
                         "top_svd_models_latest.pkl", "top_trained_models_latest.pkl"]

    for filename in latest_filenames:
        if filename in retrain_files_by_name:
            download_file(retrain_files_by_name[filename]["id"], str(retrain_files_dir / filename))
            print(f"Downloaded {filename} from Drive")
        else:
            print(f"{filename} not found on Drive -> this looks like the first-ever retrain cycle")

# Drive sync: treat Drive as the source of truth, local disk as a disposable cache
def download_current_state_from_drive_previous():
    drive_base_files = list_files_in_folder(folder_id=DRIVE_FOLDER_ID)
    base_files_by_name = {f["name"]: f for f in drive_base_files}

    files_to_fetch = BASE_FILES + [str(AUDIT_LOG_PATH)]
    for filename in files_to_fetch:
        if filename in base_files_by_name:
            download_file(base_files_by_name[filename]["id"], filename)
            print(f"Downloaded {filename} from Drive")
        else:
            print(f"{filename} not found on Drive -> using local copy if it exists")

    retrain_files_dir = Path("retrain_files")
    retrain_files_dir.mkdir(exist_ok=True)

    drive_retrain_files = list_files_in_folder(folder_id=RETRAIN_FOLDER_ID)
    retrain_files_by_name = {f["name"]: f for f in drive_retrain_files}

    latest_filenames = ["retrain_state.json", "top_models_latest_metrics.json",
                         "top_svd_models_latest.pkl", "top_trained_models_latest.pkl"]

    for filename in latest_filenames:
        if filename in retrain_files_by_name:
            download_file(retrain_files_by_name[filename]["id"], str(retrain_files_dir / filename))
            print(f"Downloaded {filename} from Drive")
        else:
            print(f"{filename} not found on Drive -> this looks like the first-ever retrain cycle")


# function that evaluates the new models and gives their metrics
def evaluate_model(X, y_target, labels, cv):
    model = LogisticRegression(class_weight="balanced", random_state=random_state, max_iter=1000) ## agregar el check de otros modelos

    # plain macro-F2 -> same scorer as the original model-selection pass, gives
    # you CVmean/CVstd comparable to what's already in models_results_table.csv
    macro_cv_scores = cross_val_score(
        model, X, y_target, cv=cv,
        scoring=lambda est, X, y: fbeta_score(y, est.predict(X), beta=2, average="macro", zero_division=0)
    )

    # executive-weighted F2 -> the project's specific priority scorer
    exec_weighted_cv_scores = cross_val_score(
        model, X, y_target, cv=cv,
        scoring=lambda est, X, y: np.average(
            fbeta_score(y, est.predict(X), beta=2, average=None, zero_division=0),
            weights=[CLASS_WEIGHTS[label] for label in labels]
        )
    )

    y_pred_oof = cross_val_predict(model, X, y_target, cv=cv, method="predict")
    y_prob_oof = cross_val_predict(model, X, y_target, cv=cv, method="predict_proba")

    recall_per_class = recall_score(y_target, y_pred_oof, average=None, labels=range(len(labels)), zero_division=0)
    precision_per_class = precision_score(y_target, y_pred_oof, average=None, labels=range(len(labels)), zero_division=0)

    conf_df = pd.DataFrame(
        confusion_matrix(y_target, y_pred_oof, labels=range(len(labels))),
        index=labels, columns=labels,
    )

    metrics = {
        "CVmean": round(macro_cv_scores.mean(), 4),
        "CVstd": round(macro_cv_scores.std(), 4),
        "CVmean_exec_weighted_f2": round(exec_weighted_cv_scores.mean(), 4),
        "MCC_oof": round(matthews_corrcoef(y_target, y_pred_oof), 4),
        "executive_to_gral_rate": round(conf_df.loc["executive", "gral"] / conf_df.loc["executive"].sum(), 4),
        "tracking_to_gral_rate": round(conf_df.loc["tracking", "gral"] / conf_df.loc["tracking"].sum(), 4),
    }

    for class_name, recall_val, precision_val in zip(labels, recall_per_class, precision_per_class):
        metrics[f"recall_{class_name}_oof"] = round(recall_val, 4)
        metrics[f"precision_{class_name}_oof"] = round(precision_val, 4)

    for i, class_name in enumerate(labels):
        y_true_binary = (y_target == i).astype(int)
        metrics[f"AUC-PR_{class_name}_oof"] = round(average_precision_score(y_true_binary, y_prob_oof[:, i]), 4)

    # fit the final model on all current data
    model.fit(X, y_target)

    return model, metrics


def main():

    download_current_state_from_drive()   # always check Drive first; local files are just a cache

    retrain_files_dir = Path("retrain_files") # defines a directory path for storing, organizing, and retrieving the required files or items
    retrain_files_dir.mkdir(exist_ok=True) # creates the 'files' folder
    state_path = retrain_files_dir / "retrain_state.json" # builds the path: files/retrain_state.json, this file stores
    # the date of the last run and the message count
    previous_metrics_path = retrain_files_dir / "top_models_latest_metrics.json"

    if FORCE_RETRAIN:
        retrain_needed = True
        print("FORCE_RETRAIN is True -> skipping the day/message-count gates.")
        required_messages = get_required_messages_as_df()
        print(f"Fetched {len(required_messages)} messages")
    else:
        retrain_needed = should_retrain_first_time(state_path)

        if retrain_needed == True:
            print(f"No previous retrain recorded -> retraining.")
            required_messages = get_required_messages_as_df()
            print(f"Fetched {len(required_messages)} messages")
        else:
            retrain_needed, days_elapsed = should_retrain_days_elapsed(state_path)

            if retrain_needed == True:
                print(f"{days_elapsed} days since the last retraining.")

                required_messages = get_required_messages_as_df()
                print(f"Fetched {len(required_messages)} messages")

                retrain_needed, new_messages = should_retrain_new_messages_amount(state_path, len(required_messages))

                if retrain_needed == True:
                    print(f"{new_messages} new messages since last retrain -> retraining.")
                else:
                    print(f"Only {new_messages} new messages since last retrain (need at least {MIN_NEW_MESSAGES_TO_BOTHER} new messages) -> NOT training.")

            else:
                print(f"Only {days_elapsed} days have occurred since the last re-train (need at least {MIN_DAYS_BETWEEN_RETRAINS} days) -> NOT retraining.")



    if not retrain_needed:
        return # does nothing if no retrain is needed -> doesn't run code below


    # csv sync runs here once, regardless of which branch triggered the retrain
    if REQUIRED_MESSAGES_CSV_PATH.exists():
        existing_required_messages = pd.read_csv(REQUIRED_MESSAGES_CSV_PATH)
        new_rows = required_messages[~required_messages["id"].isin(existing_required_messages["id"])].copy()

        if not new_rows.empty:
            new_rows.to_csv(REQUIRED_MESSAGES_CSV_PATH, mode="a", header=False, index=False)
            print(f"Appended {len(new_rows)} new rows to {REQUIRED_MESSAGES_CSV_PATH}")
        else:
            print("No new rows to append -> required_messages.csv is already up to date")

        required_messages = pd.read_csv(REQUIRED_MESSAGES_CSV_PATH)
    else:
        required_messages.to_csv(REQUIRED_MESSAGES_CSV_PATH, index=False)
        print(f"Created {REQUIRED_MESSAGES_CSV_PATH} with {len(required_messages)} rows")


    with open("top_original_dimensions.json", "r") as f:
        top_original_dimensions = json.load(f) # get the original Open AI embedding dimensions from the top models

    # retrieve the SVD reduction for the top chosen embeddings
    previous_svd_models = joblib.load('top_svd.pkl')

    # load the label encoder
    le = joblib.load('label_encoder.pkl')
    # encode the required messages 'state_next'
    y_target = le.transform(required_messages["state_next"])
    labels = list(le.classes_)
    # set up the same 5-fold cross-validation splitter
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    with open("top_embeddings_and_models.json", "r") as f:
        top_embeddings_and_models = json.load(f)

    top_embeddings = top_embeddings_and_models["top_embeddings"]
    top_models = top_embeddings_and_models["top_models"]

    # embed the messages with the 3 chosen embeddings (once per unique raw dimension,
    # not once per pick -> example: var80_1536 and var85_1536 share the same 1536 embedding)
    original_dims = {int(v) for v in top_original_dimensions.values()}
    embedded_messages = {
        dim: embed_messages_with_dim(required_messages, dim, "message_current")
        for dim in original_dims
    }

    # empty dictionaries to collect this cycle's results
    new_trained_models = {}
    new_svd_models = {}
    new_metrics = {}

    for embedding_key, model_key in zip(top_embeddings, top_models):
        #print(f"Starting {embedding_key}_{model_key}...")

        original_dim = int(embedding_key.split("_")[-1])
        embedded_messages_dim = embedded_messages[original_dim]

        if previous_svd_models[embedding_key] is None:
            X = embedded_messages_dim
            svd = None
        else:
            n_components = previous_svd_models[embedding_key].n_components
            svd = TruncatedSVD(n_components=n_components, random_state=random_state)
            X = svd.fit_transform(embedded_messages_dim)

        # X are the required_messages that have been embedded and reduced with SVD (if necessary by the top model)
        model, metrics = evaluate_model(X, y_target, labels, cv)
        new_trained_models[f"{embedding_key}_{model_key}"] = model
        new_svd_models[embedding_key] = svd
        new_metrics[f"{embedding_key}_{model_key}"] = metrics
        #print(f"Finished {embedding_key}_{model_key}: {metrics}")

    metrics_df = pd.DataFrame(new_metrics).T
    metrics_df = metrics_df.sort_values("CVmean_exec_weighted_f2", ascending=False)
    metrics_df.index.name = "embedding_model"
    metrics_df = metrics_df.reset_index()
    metrics_df[["Embedding", "Model"]] = metrics_df["embedding_model"].str.rsplit("_", n=1, expand=True)
    plot_top_models_heatmap_for_retraining(metrics_df, top_embeddings, top_models, save_path = retrain_files_dir / "top_models_heatmap_latest_run.png")
    #print("\n" + metrics_df.to_string())

    # --- everything below runs ONCE, after all 3 models are trained -- not inside the loop ---

    promote = True # boolean variable that determines if we should promote the new models or not

    regressions = [] # to collect what went wrong, if anything, for a permanent record

    if previous_metrics_path.exists(): # checks if "files/top_models_latest_metrics.json" exists

        with open(previous_metrics_path, "r") as f: # saves "top_models_latest_metrics.json" in local
            # previous_metrics variable
            previous_metrics = json.load(f)

        for key, metrics in new_metrics.items():

            prev = previous_metrics.get(key)

            if prev is None:
                continue # skips the remaining code in the iteration

            for metric_name, direction in METRICS_TO_GUARD.items():
                change = (prev[metric_name] - metrics[metric_name]) if direction == "higher_is_better" else (
                            metrics[metric_name] - prev[metric_name])

                if change > REGRESSION_TOLERANCE:
                    promote = False
                    reason_text = f"{key}: {metric_name} moved {change:.3f} in the wrong direction"
                    regressions.append(reason_text)
                    print(f"  REGRESSION on {reason_text} -> blocking promotion")

            # CVstd: for visibility, but won't block promotion
            cvstd_change = metrics["CVstd"] - prev["CVstd"]
            if cvstd_change > CVSTD_WARNING_THRESHOLD:
                print(f"  NOTE on {key}: CVstd rose {cvstd_change:.3f} -> results less stable this cycle, worth a look, not blocking promotion")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(new_trained_models, retrain_files_dir / f"top_trained_models_{timestamp}.pkl")
    joblib.dump(new_svd_models, retrain_files_dir / f"top_svd_models_{timestamp}.pkl")
    with open(retrain_files_dir / f"top_models_metrics_{timestamp}.json", "w") as f:
        json.dump(new_metrics, f, indent=2)
    with open(retrain_files_dir / f"promotion_decision_{timestamp}.json", "w") as f:
        json.dump({"promoted": promote, "regressions": regressions}, f, indent=2)

    if promote:
        joblib.dump(new_trained_models, retrain_files_dir / "top_trained_models_latest.pkl")
        joblib.dump(new_svd_models, retrain_files_dir / "top_svd_models_latest.pkl")
        with open(previous_metrics_path, "w") as f:
            json.dump(new_metrics, f, indent=2)
        print("Promoted new models to _latest")
    else:
        print("NOT promoted -> previous _latest models remain in production.")

    with open(state_path, "w") as f:
        json.dump({"last_run": datetime.now().isoformat(), "message_count": len(required_messages)}, f, indent=2)

    # uploads the new cycle's files and prunes Drive down to keep my last KEEP_LAST_N (5) timestamped
    # snapshots every retrain cycle, automatically
    files_to_upload = [
        retrain_files_dir / f"top_trained_models_{timestamp}.pkl",
        retrain_files_dir / f"top_svd_models_{timestamp}.pkl",
        retrain_files_dir / f"top_models_metrics_{timestamp}.json",
        retrain_files_dir / f"promotion_decision_{timestamp}.json",
        state_path,
    ]
    if promote:
        files_to_upload += [
            retrain_files_dir / "top_trained_models_latest.pkl",
            retrain_files_dir / "top_svd_models_latest.pkl",
            previous_metrics_path,
        ]

    try:
        sync_retrain_folder_to_drive(files_to_upload, folder_id=RETRAIN_FOLDER_ID, keep_last_n=5)
    except Exception as e:
        print(f"WARNING: Drive upload failed -> local files are current, but Drive is now out of sync: {e}")


if __name__ == "__main__":
    main()