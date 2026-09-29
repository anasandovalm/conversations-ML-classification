# IMPORT LIBRARIES
import os  # to interact with the operating system, ie, opening a file
from pathlib import Path
# from multiprocessing.synchronize import SEM_VALUE_MAX
import copy
import numpy as np
import pandas as pd
from dotenv import load_dotenv  # used to load enviroments variables from a .env file
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
import tiktoken
from supabase import create_client  # import create_client module directly from the database in supabase


load_dotenv()  # this function searches for a .env file in the current folder or its parent directories
from openai import OpenAI
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, make_scorer
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
import matplotlib.pyplot as plt
import joblib # in order to save the sklearn components
import json # to save the dictionaries
from kneed import KneeLocator # function to find the "elbow" of a plot
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import (confusion_matrix, matthews_corrcoef, precision_score, ConfusionMatrixDisplay, fbeta_score,
                             recall_score, average_precision_score)
from warnings import simplefilter



# SUPABASE KEYS AND CONNECTIONS -> database
SUPABASE_API_KEY = os.getenv("SUPABASE_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
supabase_client = create_client(
    supabase_key=SUPABASE_API_KEY,
    supabase_url=SUPABASE_URL
)

# OPENAI KEYS AND CONNECTIONS -> embeddings (LLM)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# TABLES FROM THE DATABASE WE'LL USE
tlb_conversaciones = "conversaciones"
# Variables: id, telefono, rol, mensaje, estado_en_momento, created_at, business_unit

random_state = 42

CONTEXT_CAP = 15  # 15 is the p75 of real transition distances across 2,193 classification points -- see prior analysis



# FUNCTIONS:


# function that counts the TOTAL number of rows in a table
def get_row_count(tbl):
    result = (supabase_client
              .table(tbl)
              .select("*", count="exact")
              .execute())
    return result.count


# function that returns the table, only returns 1k rows though
def get_data_table(tbl):
    result = (supabase_client
              .table(tbl)
              .select("*")
              #.limit(5)
              .execute())
    if result.data:
        return result.data
    return None


# function to get all the rows of the table (without the supabase 1k limit) as a pandas dataframe
# pagination is used to avoid overloads
def get_data_table_allrows_as_df(tbl):
    all_data = []
    start_index = 0
    page_size = 1000

    while True:
        result = (supabase_client
                  .table(tbl)
                  .select("*")
                  .order("id") # explicitly ordering the queries by ID to avoid erratic pagination
                  .range(start_index, start_index + page_size - 1)
                  .execute())

        if not result.data:
            break # breaks the loop if the query is empty

        all_data.extend(result.data) # adds each element to the empty list
        start_index += page_size

    return pd.DataFrame(all_data)

# this function builds a 'context window' or a number of messages that
def build_context_window(group, current_index, transition_indices, cap= CONTEXT_CAP):
    # group -> one conversation's (same telephone) full message history
    # current_index -> row position within that group in the message currently being classified
    # transition_indices -> list of positions where 'estado_en_momento' (or 'state_next') actually changed value

    prior_transitions = [t for t in transition_indices if t <= current_index] # gives all the transition points
    # (where 'estado_en_momento' changed that happened at or before this message
    last_transition = prior_transitions[-1] if prior_transitions else 0
    # grabs the last transition before the current message
    # else 0 -> if there's no earlier transition, starts from the beginning of the conversation

    start_index = max(last_transition, current_index - cap + 1)
    # last_Transition -> go back exactly to where the topic last changed
    # current_index - cap + 1 -> go back exactly 'cap' (15) messages
    # we use max() to pick whichever of the two is closer to the current message

    window = group.iloc[start_index:current_index + 1]
    # positional slicing

    # always include the conversation's opening message too, even if it falls before the transition boundary -> it's
    # often the thing that gives later messages their meaning
    if start_index > 0:
        opening_row = group.iloc[[0]]
        window = pd.concat([opening_row, window])

    lines = [f"{'Usuario' if row.rol == 'user' else 'Asistente'}: {row.mensaje}" for _, row in window.iterrows()]
    # window.iterrows() walks through the sliced DataFrame one row at a time, giving us (index, row) pairs

    return "\n".join(lines)


# function to get all the messages of the table (without the supabase 1k limit) as a pandas dataframe & with conditions
    # NON-VALID VALUES!!: '{{contact}}',      '{{phone}}',         '@phone'
def get_messages_with_conditions_as_df(tbl):
    all_data = []
    start_index = 0
    page_size = 1000

    while True:
        # breakpoint() # debugger ## INVESTIGAR BREAKPOINT()
        result = (supabase_client
                  .table(tbl)
                  .select("*")
                  .eq("business_unit", "trg")
                  .neq("telefono", "{{contact}}") #["{{contact}}", "{{phone}}", "@phone"]
                  .neq("telefono", "{{phone}}")
                  .neq("telefono", "@phone")
                  .neq("estado_en_momento", "seleccion_canal")
                  .order("telefono") # first, order by telephone
                  .order("created_at", desc = False) # then, order by the messages in chronological order
                  .range(start_index, start_index + page_size - 1)
                  .execute())

        aux={}
        for item in result.data:
            if item["estado_en_momento"] in aux:
                aux[item["estado_en_momento"]] += 1
            else:
                aux[item["estado_en_momento"]] = 1
        # breakpoint()

        if not result.data:
            break # breaks the loop if the query is empty

        all_data.extend(result.data) # adds each element to the empty list
        start_index += page_size

    return pd.DataFrame(all_data)


def get_required_messages_as_df():
    all_data = get_messages_with_conditions_as_df(tlb_conversaciones)
    all_data = all_data.sort_values(["telefono", "created_at"]).reset_index(drop=True)

    rows = []

    for telefono, group in all_data.groupby("telefono"):
        group = group.reset_index(drop=True)
        states = group["estado_en_momento"].tolist()

        transition_indices = [0]
        for i in range(1, len(states)):
            if states[i] != states[i - 1]:
                transition_indices.append(i)

        for i in range(len(group) - 1):
            current_row = group.iloc[i]
            next_row = group.iloc[i + 1]

            if (current_row.estado_en_momento == "gral"
                    and next_row.estado_en_momento != "new"
                    and current_row.rol == "user"
                    and next_row.rol == "assistant"):

                context_text = build_context_window(group, i, transition_indices)

                rows.append({
                    "id": current_row.id,
                    "created_at": current_row.created_at,
                    "telefono": current_row.telefono,
                    "message_current": context_text,
                    "id_assistant": next_row.id,
                    "state_next": next_row.estado_en_momento
                })

    required_messages = pd.DataFrame(rows, columns=["id", "created_at", "telefono", "message_current", "id_assistant", "state_next"])

    return required_messages

## EMBED THE MESSAGES

# function to embed the messages
def embed_messages_with_dim(df, dim, column):
    messages = df[column].dropna().to_list()

    encoding = tiktoken.get_encoding("cl100k_base")  # matches text-embedding-3-small's tokenizer
    MAX_ITEMS_PER_BATCH = 2048
    MAX_TOKENS_PER_BATCH = 280000  # a safety margin under the real 300,000 limit

    batches = []
    current_batch = []
    current_batch_tokens = 0

    for message in messages:
        message_tokens = len(encoding.encode(message))

        if (len(current_batch) >= MAX_ITEMS_PER_BATCH
                or current_batch_tokens + message_tokens > MAX_TOKENS_PER_BATCH):
            batches.append(current_batch)
            current_batch = []
            current_batch_tokens = 0

        current_batch.append(message)
        current_batch_tokens += message_tokens

    if current_batch:
        batches.append(current_batch)

    all_embeddings = []
    for batch in batches:
        response = openai_client.embeddings.create(
            input=batch,
            model="text-embedding-3-small",
            dimensions=dim
        )
        all_embeddings.extend(item.embedding for item in response.data)

    return np.array(all_embeddings)

# function to evaluate which number of dimensions for the embedding is better using KMeans
def evaluate_dimensions_and_plot(df_embeddings, dimensions, n_clusters=3):
    # the number os clusters is equal to 3 as we have 3 states for each message: new, gral & executive
    results={}

    for dim in dimensions:
        # print(f"Embedding with {dim} dimensions:")
        embeddings = embed_messages_with_dim(df_embeddings, dim=dim, column="message_current")

        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10) # n_init=10 is the default -> runs KMeans 10
        # times with different centroid initialization
        labels = kmeans.fit_predict(embeddings) # array with length equal to the number of messages, it predicts an
        # integer number for each message corresponding to a different cluster, in this case we have values: 0, 1 & 2
        no_reduced_embedding_dimensions = dim # embeddings.shape[1]
        S_S = silhouette_score(embeddings, labels)
        WCSS = kmeans.inertia_

        results[dim] = {
            "silhouette_score": S_S,
            "labels": labels,
            "inertia": WCSS # or WCSS (Within Cluster Sum of Scores)
        }
        # print(f"Number of dimensions: {dim:4d} | Silhouette score: {results[dim]['silhouette_score']:.4f} | WCSS: {kmeans.inertia_:.2f}")
        plot_PCAs_2d(embeddings, labels, dim, no_reduced_embedding_dimensions, S_S, WCSS, title_prefix="Original")
    return results

# function to evaluate KMeans on the embeddings (original & reduced)
def evaluate_embeddings_and_plot(embeddings_dict, n_clusters=3, title_prefix="Original"):
    # the number os clusters is equal to 3 as we have 3 states for each message: new, gral & executive
    results={}

    for dim, embeddings in embeddings_dict.items():
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10) # n_init=10 is the default -> runs KMeans 10
        # times with different centroid initialization
        labels = kmeans.fit_predict(embeddings) # array with length equal to the number of messages, it predicts an
        # integer number for each message corresponding to a different cluster, in this case we have values: 0, 1 & 2
        no_reduced_embedding_dimensions = embeddings_dict[dim].shape[1]
        score = silhouette_score(embeddings, labels)
        wcss = kmeans.inertia_

        results[dim] = {
            "silhouette_score": score,
            "labels": labels,
            "inertia": wcss # or WCSS (Within Cluster Sum of Scores)
        }
        # print(f"Number of dimensions: {dim:4d} | Silhouette score: {results[dim]['silhouette_score']:.4f} | WCSS: {kmeans.inertia_:.2f}")
        plot_PCAs_2d(embeddings, labels, dim,
                     no_reduced_embedding_dimensions=no_reduced_embedding_dimensions,
                     S_S=score,
                     WCSS=wcss,
                     title_prefix=title_prefix)


    return results


def plot_PCAs_2d(embeddings, labels, dim, no_reduced_embedding_dimensions, S_S, WCSS, title_prefix="Original"):
    # Reduce to 2D with PCA
    pca = PCA(n_components=2, random_state=random_state) # to be able to plot in 2D
    pca_components = pca.fit_transform(embeddings) # array of size (no. datapoints x no. components (PCA's))

    x = pca_components[:, 0]  # PCA 1
    y = pca_components[:, 1]  # PCA 2

    plt.figure(figsize=(8, 8))
    plt.scatter(x, y, s=20, c=labels, cmap='viridis') # s is the size of the markers, c are the marker colors
    plt.xlabel('pc1')
    plt.ylabel('pc2')
    plt.title(f"KMeans Clusters - {title_prefix}\n"
              f" for {dim} dimensions with reduced {no_reduced_embedding_dimensions} dimensions\n"
              f"Silhouette score: {S_S:.4f} | WCSS: {WCSS:.2f}")
    plt.colorbar(label='Cluster')
    plt.show()


## DIMENSIONALITY REDUCTION OF THE EMBEDDED MESSAGES USING SVD

# Note that it DOES make sense to use SVD for the OpenAI embeddings as our dataset is relatively small.
# Also, as SVD removes the dimensions of the embeddings that have little variation, it reduces noise.
# With the dimensionality reduction we can optimize the model times.

# However, OpenAI embeddings are already heavily compressed, so we might lose important information.

# Therefore, we'll try the models with the SVD reduced embeddings and with the original embeddings to find the best
# approach.

# To use truncatedSVD function, we must state the desired dimensionality of the output data, which is the n_components
# parameter. The best number of dimensions is that which maximizes the variance, we'll use an elbow plot to determine
# the optimal number of components in our embeddings.

# function that plots the explained variance to find the optimal number of reduced dimensions with the "elbow" of the plot
def plot_total_explained_variance_per_dimensions(embeddings, max_components = 250):
    plt.figure(figsize=(14, 10))
    cont = 0
    no_components_per_dimension_and_variance = {}
    for k in embeddings.keys():
        cont+=1
        total_explained_variance = {}

        for i in range(1, max_components + 1):
            svd = TruncatedSVD(n_components=i, random_state=random_state)
            svd.fit(embeddings[k])
            total_explained_variance[i] = np.cumsum(svd.explained_variance_ratio_)[-1]
            # print(total_explained_variance[k])

        # find the elbow for the original embedding dimensions
        kneedle = KneeLocator(list(total_explained_variance.keys()), list(total_explained_variance.values()), curve='concave', direction='increasing')
        # our graph is concave since it plots the cumulative explained variance, same reason for using 'increasing' direction
        elbow = kneedle.knee # the elbow
        no_components_per_dimension_and_variance[(k, 'elbow')] = elbow

        plt.subplot(2, 2, cont)
        plt.plot(list(total_explained_variance.keys()), list(total_explained_variance.values()), 'bx')
        plt.xlabel('Number of Dimensions')
        plt.ylabel('Total Explained Variance')
        plt.title(f'Total Explained Variance per Reduced Dimensions for {k} Original Dimensions')

        # Add reference lines to find elbow
        plt.axhline(y=0.80, color='r', linestyle='--', label='80%')
        plt.axhline(y=0.85, color='g', linestyle='--', label='85%')
        plt.axhline(y=0.90, color='orange', linestyle='--', label='90%')
        plt.legend()

        # Add vertical line for the elbows
        plt.axvline(x=elbow, color='purple', linestyle='--', label=f'Elbow ({elbow} components)')
        plt.legend()

        # Saves the number of components that explain a certain % of variance in a dictionary
        for threshold in [0.80, 0.85]:
            values = np.array(list(total_explained_variance.values())) # convert dictionary values to a list
            n = np.argmax(values >= threshold) + 1
            no_components_per_dimension_and_variance[(k, threshold)] = n


    plt.tight_layout()  # Prevents overlapping labels
    plt.savefig("total_explained_variance_per_reduced_dimensions.png", dpi=150)
    plt.close()
    return no_components_per_dimension_and_variance




# function to apply SVD (Singular Value Decomposition) to the embedded messages
def SVD_for_embeddings(embeddings, n_components):
    svd = {}
    reduced_embeddings = {}
    total_explained_variance = {}
    for key in embeddings.keys():
        svd[key] = TruncatedSVD(n_components=n_components[key], random_state=random_state) # svd is like the "recipe" to reduce dimensions
        reduced_embeddings[key] = svd[key].fit_transform(embeddings[key])
        total_explained_variance[key] = np.cumsum(svd[key].explained_variance_ratio_)[-1] # explained_variance_ratio is a numpy arange with
        # length equal to n_components (the reduced embeddings dimension) that contains the explained variance
        # for each embedding component, when using cumsum, we get the cumulative variance, so for the total
        # explained variance we must get the last component of the explained variance cum sum, therefore
        # we use [-1]

    return reduced_embeddings, svd, total_explained_variance

def plot_target_variable_distribution_binary(target_encoded_variable):
    plt.figure(figsize=(10, 10))
    labels, counts = np.unique(target_encoded_variable, return_counts=True) # returns each label and it's corresponding count
    total_counts = sum(counts)
    plt.pie(
        counts,
        labels=[f"{label}\n({count} | {count / total_counts * 100:.2f}%)"
                for label, count in zip(labels, counts)],
        colors=['pink', 'lightskyblue']
        # autopct='%1.1f%%',
        # startangle=90
        # wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    plt.title(f"Target Variable Distribution (y_binary)\nTotal: {total_counts} messages")
    plt.show()


def plot_target_variable_distribution_encoded(target_encoded_variable, le):
    plt.figure(figsize=(10, 10))
    labels, counts = np.unique(target_encoded_variable, return_counts=True) # returns each label and it's corresponding count
    total_counts = sum(counts)
    plt.pie(
        counts,
        labels=[f"{label}\n({count} | {count / total_counts * 100:.2f}%)"
                for label, count in zip(le.classes_, counts)],
        colors=['pink', 'lightskyblue', 'coral', 'aquamarine']
        # autopct='%1.1f%%',
        # startangle=90
        # wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    plt.title(f"Target Variable Distribution (state_next)\nTotal: {total_counts} messages")
    plt.show()

def plot_target_variable_distribution(target_variable):
    plt.figure(figsize=(10, 10))
    labels, counts = np.unique(target_variable,
                                   return_counts=True)  # returns each label and it's corresponding count
    total_counts = sum(counts)
    plt.pie(
        counts,
        labels=[f"{label}\n({count} | {count / total_counts * 100:.2f}%)"
                for label, count in zip(labels, counts)],
        colors=['pink', 'powderblue', 'lightsalmon', 'gold'],
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
        # autopct='%1.1f%%',
        # startangle=90
    )
    plt.title(f"Target Variable Distribution (state_next)\nTotal: {total_counts} messages")
    plt.savefig("target_distribution.png", dpi=150)
    plt.close()

    # display the mapping of encoded integers to their counts
    # for label, count in zip(le.classes_, counts):
    #     print(
    #         f"Class: {label} (Encoded: {le.transform([label])[0]}) | Count: {count} | Percentage: {count / total_counts * 100:.2f}%")


# function to plot confusion matrix
def plot_confusion_matrix(y_test, y_pred, model_name, embedding_key, labels):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Raw counts
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, y_pred),
        display_labels=labels
    ).plot(cmap='Blues', ax=axes[0])
    axes[0].set_title(f"Counts\n{model_name} | {embedding_key}")

    # Normalized (percentages)
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, y_pred, normalize='true'),
        display_labels=labels
    ).plot(cmap='Blues', ax=axes[1])
    axes[1].set_title(f"Normalized\n{model_name} | {embedding_key}")

    plt.tight_layout()
    plt.show()

# function to plot the top models confusion matrices
def plot_confusion_matrix_from_df(conf_df, model_name, embedding_key, save_path=None):
    labels = list(conf_df.index)
    counts = conf_df.values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ConfusionMatrixDisplay(confusion_matrix=counts, display_labels=labels).plot(cmap='Blues', ax=axes[0])
    axes[0].set_title(f"Counts\n{model_name} | {embedding_key}")

    normalized = counts.astype(float) / counts.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(confusion_matrix=normalized, display_labels=labels).plot(cmap='Blues', ax=axes[1])
    axes[1].set_title(f"Normalized\n{model_name} | {embedding_key}")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)

# function to plot the heatmap for the metrics of the top trained models
def plot_top_models_heatmap(results_table, top_embeddings, top_models, save_path):
    # columns to display -- add/remove freely, just keep exact names matching results_table
    metric_cols = [
        "CVmean_exec_weighted_f2",
        "CVstd",
        "MCC_oof",
        "recall_executive_oof",
        "precision_executive_oof",
        "recall_tracking_oof",
        "precision_tracking_oof",
        "executive_to_gral_rate",
        "tracking_to_gral_rate",
        "gral_to_executive_rate",
        "tracking_to_executive_rate",
    ]

    # metrics where LOWER is better -- flipped before normalizing so color always
    # reads "darker = better", never "darker = bigger number"
    lower_is_better = {"CVstd", "executive_to_gral_rate", "gral_to_executive_rate", "tracking_to_executive_rate", "tracking_to_gral_rate",}

    # pull out exactly the (embedding, model) pairs you picked, in that order --
    # NOT just "any row matching either list", which could pull in combos you
    # didn't actually select (e.g. var85_1024 XGB if var85_1024 appears for LR)
    pairs_wanted = list(zip(top_embeddings, top_models))
    picks = results_table.set_index(["Embedding", "Model"]).loc[pairs_wanted].reset_index()
    picks = picks.sort_values("CVmean_exec_weighted_f2", ascending=False)


    display_values = picks[metric_cols].to_numpy(dtype=float)
    color_values = display_values.copy()

    for j, col in enumerate(metric_cols):
        if col in lower_is_better:
            color_values[:, j] = -color_values[:, j]
        col_min, col_max = color_values[:, j].min(), color_values[:, j].max()
        if col_max > col_min:
            color_values[:, j] = (color_values[:, j] - col_min) / (col_max - col_min)
        else:
            color_values[:, j] = 0.5  # all ties -> neutral shade

    fig, ax = plt.subplots(figsize=(1.3 * len(metric_cols), 0.8 * len(picks) + 1.2))
    ax.imshow(color_values, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(metric_cols)))
    ax.set_xticklabels(metric_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(picks)))
    ax.set_yticklabels(
        [f"{e} ({m})" for e, m in zip(picks["Embedding"], picks["Model"])], fontsize=9
    )

    # annotate every cell with its real (unnormalized) value, so you always see
    # the actual number, not just the color
    for i in range(len(picks)):
        for j in range(len(metric_cols)):
            text_color = "white" if color_values[i, j] > 0.6 else "black"
            ax.text(
                j, i, f"{display_values[i, j]:.3f}",
                ha="center", va="center", color=text_color, fontsize=8,
            )

    ax.set_title(
        "Top model candidates -- all metrics at a glance",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# function to plot the heatmap for the metrics of the top trained models
def plot_top_models_heatmap_for_retraining(results_table, top_embeddings, top_models, save_path):
    # columns to display -- add/remove freely, just keep exact names matching results_table
    metric_cols = [
        "CVmean_exec_weighted_f2",
        "CVstd",
        "MCC_oof",
        "recall_executive_oof",
        "precision_executive_oof",
        "recall_tracking_oof",
        "precision_tracking_oof",
        "executive_to_gral_rate",
        "tracking_to_gral_rate",
    ]

    # metrics where LOWER is better -- flipped before normalizing so color always
    # reads "darker = better", never "darker = bigger number"
    lower_is_better = {"CVstd", "executive_to_gral_rate", "tracking_to_gral_rate",}

    # pull out exactly the (embedding, model) pairs you picked, in that order --
    # NOT just "any row matching either list", which could pull in combos you
    # didn't actually select (e.g. var85_1024 XGB if var85_1024 appears for LR)
    pairs_wanted = list(zip(top_embeddings, top_models))
    picks = results_table.set_index(["Embedding", "Model"]).loc[pairs_wanted].reset_index()
    picks = picks.sort_values("CVmean_exec_weighted_f2", ascending=False)


    display_values = picks[metric_cols].to_numpy(dtype=float)
    color_values = display_values.copy()

    for j, col in enumerate(metric_cols):
        if col in lower_is_better:
            color_values[:, j] = -color_values[:, j]
        col_min, col_max = color_values[:, j].min(), color_values[:, j].max()
        if col_max > col_min:
            color_values[:, j] = (color_values[:, j] - col_min) / (col_max - col_min)
        else:
            color_values[:, j] = 0.5  # all ties -> neutral shade

    fig, ax = plt.subplots(figsize=(1.3 * len(metric_cols), 0.8 * len(picks) + 1.2))
    ax.imshow(color_values, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(metric_cols)))
    ax.set_xticklabels(metric_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(picks)))
    ax.set_yticklabels(
        [f"{e} ({m})" for e, m in zip(picks["Embedding"], picks["Model"])], fontsize=9
    )

    # annotate every cell with its real (unnormalized) value, so you always see
    # the actual number, not just the color
    for i in range(len(picks)):
        for j in range(len(metric_cols)):
            text_color = "white" if color_values[i, j] > 0.6 else "black"
            ax.text(
                j, i, f"{display_values[i, j]:.3f}",
                ha="center", va="center", color=text_color, fontsize=8,
            )

    ax.set_title(
        "Top model candidates -- all metrics at a glance",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# pulls every message for a single phone number, ordered chronologically -- a
# targeted query, not a full-table fetch like get_data_table()
def get_conversation_by_telefono(telefono):
    result = (
        supabase_client
        .table(tlb_conversaciones)
        .select("*")
        .eq("telefono", str(telefono))
        .order("created_at", desc=False)
        .execute()
    )
    return pd.DataFrame(result.data)

## MODELS

def main():

    pd.set_option('display.width', None)
    # ignore all future warnings
    simplefilter(action='ignore', category=FutureWarning)

    ## SAVING THE REQUIRED MESSAGES IN A CSV (AS IT IS A PD.DATAFRAME) TO AVOID UNNECESSARY RE-RUNS AND EXTRA COSTS

    # user_input = input("Do you want to get the messages or load the ones already saved? (\'get\' or \'load\')?:")
    user_input = "get" # -> required_messages.csv

    if user_input == 'get': # get the messages as of 'now' and save them in a csv
        required_messages = get_required_messages_as_df()
        required_messages.to_csv("required_messages.csv",
                                 index=False)  # if index=True, it also saves the row names, which
                                               # we don't want to as they are not significative
    else: # load the messages from the csv
        required_messages = pd.read_csv("required_messages.csv")


    ## PLOTTING THE DISTRIBUTION OF THE TARGET VARIABLE
    plot_target_variable_distribution(required_messages['state_next'])

    ## NOW, LET'S EMBED THE MESSAGES USING OPEN AI

    # FIRST, LET'S CHECK THE OPTIMAL EMBEDDING DIMENSION USING K-MEANS CLUSTERING
    # uncomment:
    #evaluate_dimensions_and_plot(required_messages, dimensions=[256, 512, 1024, 1536])

    # We see that the best options are 1024 & 1536
    dimensions = [1024, 1536]

    # user_input = input("Do you want to get the embeddings or load the ones already saved? (\'get\' or \'load\')?:")
    user_input = "get" # -> embeddings

    if user_input == 'get': # get the messages as of 'now' and save them in a csv
        ## Now, we embed the messages using OpenAI at 1024 & 1536 dimensions.
        embeddings = {}
        for dim in dimensions:
            embeddings[dim] = embed_messages_with_dim(required_messages, dim, "message_current")

        # saving 'embeddings' in a .npz file since it's a dictionary of numpy arrays
        np.savez("embeddings.npz", **{str(k): v for k, v in embeddings.items()})

        ## USING SVD TO REDUCE THE EMBEDDED MESSAGES DIMENSIONALITY

        # First, we check the amount of reduced dimensions if we use the elbow method and if we use variances at 80 & 85%
        # for the total or cumulative explained variance
        no_components_per_dimension_and_variance = plot_total_explained_variance_per_dimensions(embeddings)

        #n_components_elbow = {}
        n_components_var80 = {}
        n_components_var85 = {}

        current_dim = None
        for (dim, threshold), n_components in no_components_per_dimension_and_variance.items():
            # print header when dimension changes
            if dim != current_dim:
                # print(f"\nFor {dim} dimensions")
                current_dim = dim

            # store and print each threshold (for elbows & variances)
            #if threshold == 'elbow':
                #n_components_elbow[dim] = n_components
                # print(f"    Elbow:     {n_components} components")
            elif threshold == 0.8:
                n_components_var80[dim] = n_components
                # print(f"    80% variance:     {n_components} components")
            elif threshold == 0.85:
                n_components_var85[dim] = n_components
                # print(f"    85% variance:     {n_components} components")

        # Now, let's reduce the embeddings using Truncated SVD for the given dimensions
        #reduced_embeddings_elbow, svd_elbow, total_explained_variance_elbow = SVD_for_embeddings(embeddings,
                                                                                                # n_components_elbow)
        reduced_embeddings_var80, svd_var80, total_explained_variance_var80 = SVD_for_embeddings(embeddings,
                                                                                                 n_components_var80)
        reduced_embeddings_var85, svd_var85, total_explained_variance_var85 = SVD_for_embeddings(embeddings,
                                                                                                 n_components_var85)

        ## NOW, LET'S CHECK KMEANS AGAIN WITH THE REDUCED EMBEDDINGS
        # print("\n=== KMeans on ORIGINAL embeddings ===")
        # results_embedding_original = evaluate_embeddings_and_plot(embeddings, title_prefix="Original")
        # print("\n=== KMeans on SVD-reduced embeddings (using elbow point) ===")
        # results_embedding_original = evaluate_embeddings_and_plot(reduced_embeddings_elbow, title_prefix="SVD Elbow (16 components)")
        # print("\n=== KMeans on SVD-reduced embeddings (80% variance) ===")
        # results_embedding_var80 = evaluate_embeddings_and_plot(reduced_embeddings_var80, title_prefix="SVD 80% variance")
        # print("\n=== KMeans on SVD-reduced embeddings (85% variance) ===")
        # results_embedding_var85 = evaluate_embeddings_and_plot(reduced_embeddings_var85, title_prefix="SVD 85% variance")

        # By the silhouette scores and WCSS, we can see that SVD reduced embeddings clearly outperform the original embeddings.
        # Also, we see that the elbow threshold for SVD outperforms the 80% and 85% thresholds (51 & 53 components).
        # We also see that the 80% threshold for SVD outperforms the 85% one. This suggests the extra components for 85%
        # are adding noise rather than signal.

        ## NOW, LET'S TEST THE MODELS:

        embeddings_to_test = {}
        n_original_components= {}
        svd_models = {}

        for dim in dimensions:
            embeddings_to_test[f"original_{dim}"] = embeddings[dim]
            n_original_components[f"original_{dim}"] = dim
            svd_models[f"original_{dim}"] = None

        # for dim in dimensions: # elbow
        #     embeddings_to_test[f"elbow_{dim}"] = reduced_embeddings_elbow[dim]
        #     n_original_components[f"elbow_{dim}"] = dim
        #     svd_models[f"elbow_{dim}"] = svd_elbow[dim]

        for dim in dimensions: # var 80
            embeddings_to_test[f"var80_{dim}"] = reduced_embeddings_var80[dim]
            n_original_components[f"var80_{dim}"] = dim
            svd_models[f"var80_{dim}"] = svd_var80[dim]

        for dim in dimensions: # var 85
            embeddings_to_test[f"var85_{dim}"] = reduced_embeddings_var85[dim]
            n_original_components[f"var85_{dim}"] = dim
            svd_models[f"var85_{dim}"] = svd_var85[dim]

        # save 'embeddings_to_test' in a np savez file (as it contains numpy arrays)
        np.savez("embeddings_to_test.npz", **{k: v for k, v in embeddings_to_test.items()})

        # save 'n_original_components' to a json file (as it is a dictionary of numbers)
        with open("n_original_components.json", "w") as f:
            json.dump({k: v for k,v in n_original_components.items()}, f, indent=2)

        # save 'svd_models' to a joblib file as it has sklearn components
        joblib.dump(svd_models, "svd_models.pkl")

    else:  # load the messages from the csv
        # load the original embeddings
        #loaded_embeddings = np.load("embeddings.npz")
        #embeddings = {int(k): v for k, v in loaded_embeddings.items()}

        #plot_total_explained_variance_per_dimensions(embeddings)

        # load the embeddings to test
        loaded = np.load("embeddings_to_test.npz")
        embeddings_to_test = {k: v for k, v in loaded.items()}

        # load the SVD models
        with open("n_original_components.json", "r") as f:
            n_original_components = json.load(f)

        # load the svd models
        svd_models = joblib.load("svd_models.pkl")


    # user_input = input("Do you want to get the models or load the ones already saved? (\'get\' or \'load\')?:")
    user_input = "get" # -> models, metrics & y_target

    if user_input == 'get':

        ## NOW, LET'S TEST THE MODELS:
        # 1. Logistic Regression
        #   Since OpenAI embeddings are already linearly separable by design, a linear classifier like LR
        #   could perform well. It will probably struggle with 'executive' & 'tracking' classes
        # 2. SVM (Support Vector Machine)
        #   likely the best performer overall, specifically designed for high-dimensional small datasets
        # 3. RandomForest
        #   Solid, but may struggle with the small dataset (~528 messages). Expect lower F1 con minority classes
        # 4. XGBoost
        #   Likely the most accurate but with a high risk of overfitting. Must be careful when tuning
        #   'n_estimators' and 'max_depth'
        # 5. (Optional) k-Nearest Neighbors (KNN)

        ## STEP 1: ENCODE THE TARGET VARIABLE

        # Changing the 'state_next' variable categories from 'gral', 'executive' & 'tracking' into numbers (0,1,2)
        # using the LabelEncoder
        # NOTE: The order of the messages is preserved at every step: embedding with OpenAI, saving and loading with
        # np.savez() and np.load(), reduced embeddings with SVD fit_transform()

        # First, let's make a sanity check, to corroborate the number of messages is the same as the number of 'state_next's
        # print(f"Messages in required_messages: {len(required_messages)}")
        # print(f"Embeddings shape: {embeddings_to_test['model_1'].shape[0]}")
        # Effectively, the numbers are the same, an error could arise if there are NaN values in the messages.
        # In case there are NaN's, use this code:
        # required_messages = required_messages.dropna(subset=["message_current"]).reset_index(drop=True)

        y = required_messages["state_next"]  # target variable

        # instance the Label Encoder
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        joblib.dump(le, "label_encoder.pkl")


        # Create a dictionary that shows the mapping between the 'state_next' categories and its encodings
        mapping = dict(zip(le.classes_, range(len(le.classes_))))
        # dict() -> transforms into a dictionary
        # zip() -> binds the corresponding elements into tuples
        # print(mapping)
        # We observe that the mappins is as follows:
        # - 'executive': 0
        # - 'gral': 1
        # - 'tracking': 2

        # Now, let's check the distribution of these classes
        # get the unique categories/values and their corresponding counts
        # labels, counts = np.unique(y_encoded, return_counts=True) # returns each label and it's corresponding count

        # We observe that the classes as distributed as follows:
        # - 'gral' (encoded: 1) represents 95.65%
        # - 'executive' (encoded: 0) represents 3.98%
        # - tracking' (encoded:2) represents 0.38%

        # variable to choose which encoding of the target variable to test (2 or 3 categories)
        labels = list(le.classes_) # labels = ['executive', 'gral', 'tracking']
        y_target = y_encoded


        # STEP 2: DEFINE THE CROSS-VALIDATION STRATEGY
        # We'll use stratified KFold, instead of regular KFold due to the imbalanced classes in the target variable
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        # shuffle = True (default is False) due
        # to the messages being ordered by first 'telefono' and then by 'created_at', we shuffle to have representative folds
        macro_f2_scorer = make_scorer(fbeta_score, beta=2, average="macro")

        ## STEP 3: DEFINITION OF THE MODELS

        # grid parameters for SVM
        param_grid_svm = [

            {'estimator__kernel': ['rbf'],
             # Radial Basis Function (RBF) kernel is the default. It's the most popular and default kernel. It measures
             # the distance-based similarity between points, creating smooth, curved boundaries that adapt to complex
             # clusters.
             'estimator__C': [0.1, 1, 10, 100],
             # critical regularization parameter -> determines the balance between
             # the smooth decision boundary and the maximization of the margin, default is 1.0
             # low C -> wider margin, more regularization, simple boundary, less overfitting
             # high C -> narrower margin, fits training data more strictly, risk of overfitting
             'estimator__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
             # defines how far the influence of a single
             # training example reaches, directly controlling the smoothness or complexity of the model's decision boundary
             # low gamma ->  Means a point's influence extends far. This results in a smoother, simpler boundary, thus
             # grouping more points together and producing a smoother, more generalized decision boundary.
             # high gamma -> Each point only influences nearby points. The similarity decays very quickly, meaning only
             # points that are extremely close to the hyperplane are considered. This means thighter, more complex boundary
             },

            {'estimator__kernel': ['linear'],
             # straight line / hyperplane boundary, evaluates data using standard dot product
             # makes sense to try it here since LR (also a linear model) showed strong performance
             'estimator__C': [0.1, 1, 10, 100]
             # no gamma here as kernel = 'linear' ignores gamma entirely
             }

        ]

        param_grid = {  # for GridSearchCV
            'max_depth': [2, 3, 4, 5, 6],  # default is 6, 3 is more conservative given the small amount of datapoints
            'n_estimators': [100, 500, 1000],  # default is 100
            'learning_rate': [0.01, 0.2, 0.3],  # default is 0.3, we could use a more conservative approach
            'scale_pos_weight': [1, None]  # default is 1
        }
        models = {
            # multiclass LR, as we have 3 categories in our target variable
            "LR": LogisticRegression(
                class_weight="balanced",  # to handle the class imbalance -> penalizes more heavily the mistakes
                # on the minority class (classes
                random_state=random_state,
                solver="lbfgs",  # this is the default
                max_iter=1000  # default is 100, we increased it to ensure convergence on high-dimensional vectors
                # Note: In recent scikit-learn versions (1.5+), the multi_class parameter is deprecated because the model
                # automatically defaults to "multinomial" whenever it detects more than two classes.
            ),
            "SVM": CalibratedClassifierCV(
                SVC(
                    class_weight="balanced",  # due to the class imbalance
                    random_state=random_state,
                ),
                ensemble=False # to return the probabilities as well (not only the predictions)
            ),
            # "SVM":
            #     SVC(
            #         class_weight="balanced",  # due to the class imbalance
            #         random_state=random_state,
            #     ),
            "RF": RandomForestClassifier(
                n_estimators=100,  # this is the default, represents the number of trees in the forest
                class_weight="balanced",  # due to the class imbalanc
                random_state=random_state
            ),
            "XGB": XGBClassifier(
                # https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBClassifier
                # booster = 'gbtree' is the default (this is a tre--based booster)
                # we don't use a linear booster since we can't ensure if the relationship between our embeddings and the
                # target variable is linear
                # learning_rate ->  "Step size shrinkage used in update to prevent overfitting. After each boosting step,
                # we can directly get the weights of new features, and learning_rate shrinks the feature weights to make
                # the boosting process more conservative." -> to avoid overfitting
                # default value: 0.3 for tree-based boosters, 0.5 for linear booster.
                learning_rate=0.05,  # more conservative -> could be a good choice given the small amount of
                #   messages/datapoints
                n_estimators=1000,  # the default is 100
                # early_stopping_rounds = 20, # XGBoost trains for many rounds and automatically stops when performance stops
                # improving on the validation set, helps to choose a better 'n_estimators' parameter
                max_depth=3,
                # default is 6, but as we have few messages, we have a risk of overfitting, so it's better to
                # use a more conservative value
                random_state=random_state,
                eval_metric='mlogloss',  # we choose 'mlogloss' (multiclass logarithmic loss) as it penalizes more
                # confident wrong predictions than uncertain
            )  #
            #     "GSCV": GridSearchCV(
            #         XGBClassifier(
            #             random_state=random_state,
            #             eval_metric='mlogloss'', # binary classification uses logloss (negative log-likelihood),
            #             # multi-class classification uses mlogloss (multiclass logloss).
            #             scale_pos_weight=scale_pos_weight # tells XGBoost how much more to penalize mistakes on the minority class
            #             # formula: Number of negative examples / number of positive examples
            #     ),
            #         param_grid=param_grid,
            #         cv=cv, #already existing StratifiedKFold
            #         scoring='f2_beta', # primary metric
            #         n_jobs=-1, # use al CPU cores
            #         verbose=1 # print progress
            # )

        }


        ## STEP 4: SPLIT THE DATASETS FOR TRAINING & FOR TESTING -> STRATIFY
        ## STEP 5: TRAIN AND TEST THE MODELS
        ## STEP 6: EVALUATE THE METRICS
        # print(embeddings_to_test)

        # metrics dictionary
        metrics = {}

        # trained models dictionary
        trained_models = {}

        # confusion matrices dictionary
        confusion_matrices_oof = {}

        class_weights_path = Path("CLASS_WEIGHTS.json")

        if class_weights_path.exists():
            # load the CLASS WEIGHTS from the json file
            with open("CLASS_WEIGHTS.json", "r") as f:
                CLASS_WEIGHTS = json.load(f)
        else:
            CLASS_WEIGHTS = {
                "executive": 0.5,
                "gral": 0.2,
                "tracking": 0.3,
            }
        # save 'CLASS_WEIGHTS' to a json file (as it is a dictionary of numbers)
            with open("CLASS_WEIGHTS.json", "w") as f:
                json.dump(CLASS_WEIGHTS, f, indent=2)



        for embedding_key, X in embeddings_to_test.items():

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y_target,
                test_size=0.2,  # we use a 80/20 proportion as this is a standard size dataset (100 to 100k rows)
                random_state=random_state,
                stratify=y_target,  # as we have an unbalanced target variable -> so that the train & test sets
                # maintain the same percentage of class labels
            )

            for model_key, model in models.items():

                # train the model
                model.fit(X_train, y_train)

                trained_models[f"{embedding_key}_{model_key}"] = copy.deepcopy(model)

                # predict
                y_pred = model.predict(X_test)  # array with labels that assign a predicted group to the testing set
                # of size equal to 0.20 * length(messages) (or the test set size)
                y_prob = model.predict_proba(X_test)  # matrix with the probability of each message of belonging to each
                # 'state_next' category
                # array of shape (test set size x number of categories)

                # oof -> "Out of Fold"
                y_pred_oof = cross_val_predict(model, X, y_target, cv=cv, method="predict")
                # gives an out-of-fold prediction for every single one of the messages, instead for each split like
                # cross_val_score
                y_prob_oof = cross_val_predict(model, X, y_target, cv=cv, method="predict_proba")

                # 1. WEIGHTED CV MEAN -> MAIN METRIC

                #f2_beta = fbeta_score(y_test, y_pred, beta=2, average='macro')
                # This score is the F1 score, meaning the harmonic mean of precision and recall, but with
                # recall having 2 (beta) times more weight than precision,since in our case, is "worse" to miss a message
                # that actually needs attention ('tracking' or 'executive' or 1), than an executive attending a false
                # alarm message.
                # beta > 1 => weights recall more than precision

                metrics[(embedding_key, model_key, "CVmean_exec_weighted_f2")]= cross_val_score(
                    model, X, y_target, cv=cv,
                    scoring=lambda est, X, y: np.average(
                        fbeta_score(y, est.predict(X), beta=2, average=None, zero_division=0),
                        weights=[CLASS_WEIGHTS[label] for label in labels]
                    )
                ).mean()
                #   Remembering that:
                # Precision = TP / (TP + FP) -> represents ratio of true positives vs model predicted positives
                # Recall = TP / (TP + FN) -> represents ratio of true positives vs actual positives

                # 2. MCC (Matthews correlation coefficient) -> IMBALANCE CHECK
                # Is used in ML as a measure of the quality of binary and multiclass classifications.
                # +1 represents a perfect prediction, 0 an average random prediction and -1 and inverse prediction.
                # MCC = (TP×TN - FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))
                # Is the only metric that considers all 4 cells of the confusion matrix simultaneously (TN, TP, FN, FP)
                metrics[(embedding_key, model_key, "MCC_oof")] = matthews_corrcoef(y_target, y_pred_oof)
                # metrics[(embedding_key, model_key, "MCC")] = matthews_corrcoef(y_test, y_pred)

                # 3. CV scores -> SECONDARY METRICS SINCE THEY ARE THE F2 BETA METRIC ACROSS THE VALIDATION FOLDS
                cv_scores = cross_val_score(model, X, y_target, cv=cv, scoring=macro_f2_scorer)
                metrics[(embedding_key, model_key, "CVmean")] = cv_scores.mean() # PRIMARY METRIC
                metrics[(embedding_key, model_key, "CVstd")] = cv_scores.std() # STABILITY CHECK
                # lower



                # 4. Recall (Catch-rate) & Precision per class

                recall_per_class = recall_score(
                    y_target, y_pred_oof, average=None, labels=range(len(labels)), zero_division=0
                )


                precision_per_class = precision_score(
                    y_target, y_pred_oof, average=None, labels=range(len(labels)), zero_division=0
                )

                for i, class_name in enumerate(labels):
                    metrics[(embedding_key, model_key, f"recall_{class_name}_oof")]  = recall_per_class[i]
                    metrics[(embedding_key, model_key, f"precision_{class_name}_oof")] = precision_per_class[i]

                # confusion matrix -> to calculate the next metrics
                conf_df = pd.DataFrame(
                    confusion_matrix(y_target, y_pred_oof, labels=range(len(labels))),
                    index=labels,
                    columns=labels,
                ) # rows -> true labels, columns -> predicted
                confusion_matrices_oof[(embedding_key, model_key)] = conf_df


                # we specially want to avoid errors on the two minority classes 'tracking' & 'executive'
                # next, we see true tracking predicted as executive and vice versa


                metrics[(embedding_key, model_key, "executive_to_gral_rate")] = conf_df.loc["executive", "gral"] / \
                                                                                conf_df.loc["executive"].sum()

                metrics[(embedding_key, model_key, "tracking_to_gral_rate")] = conf_df.loc["tracking", "gral"] / \
                                                                                conf_df.loc["tracking"].sum()

                # true executive predicted as tracking (the reverse error)
                #metrics[(embedding_key, model_key, "executive_to_tracking_rate")] = conf_df.loc["executive", "tracking"] / conf_df.loc["executive"].sum()

                metrics[(embedding_key, model_key, "gral_to_executive_rate")] = conf_df.loc["gral", "executive"] / \
                                                                                    conf_df.loc["gral"].sum()



                # true tracking predicted as executive, as a fraction of all true tracking cases
                metrics[(embedding_key, model_key, "tracking_to_executive_rate")] = conf_df.loc["tracking", "executive"] / \
                                                                                    conf_df.loc["tracking"].sum()





                # metrics[(embedding_key, model_key, "recall_executive")] = recall_score(y_test, y_pred, average=None, zero_division=0)[0]
                # # [0] since the 'executive' class corresponds with label encoding '0'
                # metrics[(embedding_key, model_key, "precision_executive")] = precision_score(y_test, y_pred, average=None, zero_division=0)[0]
                # metrics[(embedding_key, model_key, "recall_tracking")] = recall_score(y_test, y_pred, average=None, zero_division=0)[2]
                # # [0] since the 'tracking' class corresponds with label encoding '2'
                # metrics[(embedding_key, model_key, "precision_tracking")] = precision_score(y_test, y_pred, average=None, zero_division=0)[2]




                # 5. AUC-PR for the minority classes -> Area Under the Curve - Precision Recall
                # The random classifier baseline for PR is not 0.5 like in ROC, it equals the prevalence of the positive
                # class (~4% for tracking). It's better than AUC-ROC for imbalanced classes

                for class_name in labels:
                    y_true_binary = (y == class_name).astype(int)
                    class_col = labels.index(
                        class_name)  # just a lookup into the probability matrix, not stored/reused elsewhere
                    metrics[(embedding_key, model_key, f"AUC-PR_{class_name}_oof")] = average_precision_score(y_true_binary, y_prob_oof[:, class_col])

                # for i, class_name in enumerate(le.classes_):
                #     y_true_binary = (y_test == i).astype(int)  # 1 where this class, 0 elsewhere
                #     auc_pr = average_precision_score(y_true_binary, y_prob[:, i])
                #     metrics[(embedding_key, model_key, f"AUC-PR_{class_name}")] = auc_pr

                # Note that AUC-ROC won't be used as a metric, given the great imbalances of the classes


                # 6. Confusion matrix
                #conf_mat = confusion_matrix(y_test, y_pred)
                #metrics[(embedding_key, model_key, "ConfMat")] = conf_mat
                # plot_confusion_matrix(y_test=y_test, y_pred=y_pred, model_name=model_key, embedding_key=embedding_key, labels=labels)


        joblib.dump(trained_models, "trained_models.pkl")

        joblib.dump(confusion_matrices_oof, "confusion_matrices_oof.pkl")

        # STEP 7: SHOW THE RESULTS

        rows = []

        for (embedding_key, model_key, metric_name), value in metrics.items():
            if metric_name != "ConfMat":  # skip confusion matrix
                rows.append({
                    "Embedding": embedding_key,
                    "Reduced_Dim": svd_models[embedding_key].n_components if svd_models[
                                                                                 embedding_key] is not None else None,
                    "Model": model_key,
                    "Metric": metric_name,
                    "Value": round(value, 4)
                })

        # pivot to wide format (metrics as columns)
        results_table = pd.DataFrame(rows).pivot_table(
            index=["Embedding", "Model"],
            columns="Metric",
            values="Value"
        ).reset_index()


        # reorder columns
        results_table = results_table[
            ["Embedding", "Model",
             "CVmean_exec_weighted_f2",
             "CVmean", "CVstd", # primary metrics and stability check
             "MCC_oof", # secondary  metrics
             "recall_executive_oof", "precision_executive_oof", "AUC-PR_executive_oof",
             "recall_tracking_oof", "precision_tracking_oof", "AUC-PR_tracking_oof",
             "recall_gral_oof", "precision_gral_oof", "AUC-PR_gral_oof",
             "executive_to_gral_rate", "tracking_to_gral_rate",
             "gral_to_executive_rate", "tracking_to_executive_rate",
              ]]

        # print sorted by F2 beta score to see the winner
        # print(results_table.sort_values("f2_beta", ascending=False).to_string(index=False))
        results_table.to_csv("models_results_table.csv", index=False)

        # for (embedding_key, model_key, metric_name), value in metrics.items():
        #     if metric_name == "ConfMat":  # skip confusion matrix
        #         print(f"Confusion Matrix for {embedding_key}, {model_key}:")
        #         print(value)

    else: # load 'trained_models' & 'results_table'

        le = joblib.load("label_encoder.pkl")

        le = joblib.load("label_encoder.pkl")

        required_messages = pd.read_csv("required_messages.csv")
        y_target = le.transform(required_messages["state_next"])
        labels = list(le.classes_)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

        results_table = pd.read_csv("models_results_table.csv")

        trained_models = joblib.load("trained_models.pkl")

        confusion_matrices_oof = joblib.load("confusion_matrices_oof.pkl")

    # REMEMBER THAT:
    # - RECALL -> is the model safe to deploy? are we missing many FN -> should be closer to 70-85%
    # - MCC -> tells us if the model is actually learning smth (or just guessing)
    # - F2 -> balances both recall and precision, with more weight to recall

    #print(results_table.sort_values("CVmean_exec_weighted_f2", ascending=False).to_string(index=False)) # by: ["CVmean", "CVstd"]
    # our top models are:
    # 1. var85_1024 with LR -> the best F2 beta score (recall is worth 2 times precision), good MCC,
    # 2. original_1024 with LR -> good F2 & MCC, relatively low CVstd (0.055), which means it's slightly less stable
    # 3. var80_1024 with LR -> the best XGB metrics
    # 4. original_1536 with LR
    # 5. original_512 with LR
    # 6. var85_512 with LR

    # GET THE TOP MODELS


    # Let'save them

    # user_input = input("Do you want to get the messages or load the ones already saved? (\'get\' or \'load\')?:")
    user_input = "get" # -> top models and embeddings

    if user_input == 'get': # get the messages as of 'now' and save them in files



        ## THESE ARE THE PICKS FOR THE TOP PERFORMING MODELS:
        #top_embeddings = results_table.sort_values("CVmean_exec_weighted_f2", ascending=False, ignore_index=True)["Embedding"].head(6)[0:6].tolist()
        top_embeddings = ['original_1024', 'var85_1024', 'var80_1536']
        # top_models = results_table.sort_values("CVmean_exec_weighted_f2", ascending=False, ignore_index=True)["Model"].head(6)[0:6].tolist()
        top_models = ['LR', 'LR', 'LR']
        top_original_dimensions = {k: n_original_components[k] for k in top_embeddings}
        top_svd = {k: svd_models[k] for k in top_embeddings}
        top_trained_models = {
            f"{e}_{m}": trained_models[f"{e}_{m}"]
            for e, m in zip(top_embeddings, top_models)
        }

        # saving these tops in files


        with open("top_embeddings_and_models.json", "w") as f:
            json.dump({"top_embeddings": top_embeddings, "top_models": top_models}, f, indent = 2)

        with open("top_original_dimensions.json", "w") as f:
            json.dump(top_original_dimensions, f, indent = 2)

        joblib.dump(top_svd, "top_svd.pkl")

        joblib.dump(top_trained_models, "top_trained_models.pkl")


    else: # load the messages from the files

        with open("top_embeddings_and_models.json", "r") as f:
            top_embeddings_and_models = json.load(f)

        top_embeddings = top_embeddings_and_models["top_embeddings"]
        top_models = top_embeddings_and_models["top_models"]

        with open("top_original_dimensions.json", "r") as f:
            top_original_dimensions = json.load(f)

        top_svd = joblib.load("top_svd.pkl")
        top_trained_models = joblib.load("top_trained_models.pkl")

    #print("top_embeddings_and_models: ", top_embeddings_and_models)
    print("\ntop_embeddings: ",top_embeddings)
    print("\ntop_models: ",top_models)
    print("\ntop_original_dimensions: ",top_original_dimensions)
    print("\ntop_svd: ",top_svd)
    print("\ntop_trained_models: ",top_trained_models)
    for embedding_key, model_key in zip(top_embeddings, top_models):
        plot_confusion_matrix_from_df(
            confusion_matrices_oof[(embedding_key, model_key)],
            model_key,
            embedding_key,
            save_path=f"confusion_matrix_{embedding_key}_{model_key}.png"
        )

    plot_top_models_heatmap(results_table, top_embeddings, top_models, save_path="top_models_heatmap.png"
    )


if __name__ == "__main__":
    main()
