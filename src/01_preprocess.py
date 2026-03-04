import os
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.stats.outliers_influence import variance_inflation_factor
from data_utils import all_dataset 

# --- EXHAUSTIVE Process & Ownership Metrics Filter ---
# These represent historical Git turbulence and developer assignments.
# They cannot be refactored by an LLM, so they must be isolated and frozen.
PROCESS_METRICS = [
    # Your original aliases
    "adev", "avg_dev", "nrev", "ncommits", "churn", 
    "age", "exp", "hdev", "sc", "ndev", "major", "minor",
    
    # Yatish Process Metrics
    "COMM", "ADDED_LINES", "DEL_LINES", "ADEV", "DDEV",
    
    # Yatish Ownership Metrics
    "MINOR_COMMIT", "MINOR_LINE", "MAJOR_COMMIT", "MAJOR_LINE", "OWN_COMMIT", "OWN_LINE"
]
def python_auto_spearman(df, correlation_threshold=0.7, vif_threshold=5):
    """
    Native Python implementation of AutoSpearman.
    Matches Rnalytica's logic: Spearman correlation filter + VIF filter.
    """
    # 1. Spearman Correlation Filtering
    corr_matrix = df.corr(method='spearman').abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > correlation_threshold)]
    df_filtered = df.drop(columns=to_drop)
    
    # 2. VIF Filtering
    while True:
        if df_filtered.shape[1] <= 1: break
        vif_data = [variance_inflation_factor(df_filtered.values, i) for i in range(df_filtered.shape[1])]
        max_vif = max(vif_data)
        if max_vif > vif_threshold:
            max_idx = vif_data.index(max_vif)
            df_filtered = df_filtered.drop(columns=[df_filtered.columns[max_idx]])
        else:
            break
    return df_filtered.columns.tolist()

def map_indexes_to_int(train_df, test_df):
    all_files = train_df.index.append(test_df.index).unique()
    file_to_int = {file: i for i, file in enumerate(all_files)}
    int_to_file = {i: file for file, i in file_to_int.items()}
    train_df.index = train_df.index.map(file_to_int)
    test_df.index = test_df.index.map(file_to_int)
    return train_df, test_df, int_to_file

def remove_variables(df, vars_to_remove):
    df.drop(vars_to_remove, axis=1, inplace=True, errors="ignore")

def get_df(project: str, release: str, path_data: str = "../data/project_dataset"):
    return pd.read_csv(f"{path_data}/{project}/{release}", index_col=0)

def preprocess(project, releases: list[str]):
    dataset_trn = get_df(project, releases[0])
    dataset_tst = get_df(project, releases[1])

    # --- ACTION 1: Remove uneditable process metrics ---
    remove_variables(dataset_trn, PROCESS_METRICS)
    remove_variables(dataset_tst, PROCESS_METRICS)

    # Standard clean up
    dataset_trn = dataset_trn[~dataset_trn.index.duplicated(keep="first")]
    dataset_tst = dataset_tst[~dataset_tst.index.duplicated(keep="first")]

    vars_to_remove = ["HeuBug", "RealBugCount", "HeuBugCount"]
    remove_variables(dataset_trn, vars_to_remove)
    remove_variables(dataset_tst, vars_to_remove)

    dataset_trn = dataset_trn.rename(columns={"RealBug": "target"})
    dataset_tst = dataset_tst.rename(columns={"RealBug": "target"})
    dataset_trn["target"] = dataset_trn["target"].astype(bool)
    dataset_tst["target"] = dataset_tst["target"].astype(bool)

    # Handle mapping
    dataset_trn, dataset_tst, mapping = map_indexes_to_int(dataset_trn, dataset_tst)

    # --- ACTION 2: Run Python-Native AutoSpearman ---
    X_train = dataset_trn.drop(columns=["target"]).dropna(axis=1)
    # Ensure only numeric data goes to VIF
    X_train = X_train.select_dtypes(include=[np.number])
    
    selected_features_names = python_auto_spearman(X_train)
    
    print(f"Project: {project} | Selected {len(selected_features_names)} actionable features.")

    train = dataset_trn[selected_features_names + ["target"]]
    test = dataset_tst[selected_features_names + ["target"]]

    return train, test, mapping

# ... [Keep your convert_original_dataset, organize_original_dataset, path_truncate, split_path functions the same] ...

def convert_original_dataset(dataset: Path = Path("../data/original_dataset")):
    for csv in dataset.glob("*.csv"):
        file_name = csv.name
        project, *release = file_name.split("-")
        release = "-".join(release)
        df = pd.read_csv(csv, index_col=0)
        df = df.drop_duplicates()
        Path(f"../data/project_dataset/{project}").mkdir(parents=True, exist_ok=True)
        df.to_csv(f"../data/project_dataset/{project}/{release}")

def organize_original_dataset():
    convert_original_dataset()
    for p_dir in Path("../data/project_dataset").glob("*"):
        if p_dir.is_dir():
            path_truncate(p_dir)

def path_truncate(project, base="src/"):
    print(f"Truncating paths for Project: {project.name}")
    for path in project.glob("*.csv"):
        df = pd.read_csv(path, index_col="File")
        df.index = df.index.map(lambda x: split_path(base, x))
        df.to_csv(path)

def split_path(base, path):
    if isinstance(path, str) and base in path:
        _, *tail = path.split(base)
        return base + base.join(tail)
    else:
        return path

def prepare_release_dataset():
    projects = all_dataset()
    for project, releases in projects.items():
        for i, release in enumerate(releases):
            dataset_trn, dataset_tst, mapping = preprocess(project, release)
            save_folder = f"../data/release_dataset/{project}@{i}"
            Path(save_folder).mkdir(parents=True, exist_ok=True)
            dataset_trn.to_csv(save_folder + "/train.csv", index=True)
            dataset_tst.to_csv(save_folder + "/test.csv", index=True)
            pd.DataFrame.from_dict(mapping, orient="index").to_csv(save_folder + "/mapping.csv", header=False)

if __name__ == "__main__":
    Path("../data/original_dataset").mkdir(parents=True, exist_ok=True)
    organize_original_dataset()
    prepare_release_dataset()
    print("🚀 Preprocessing complete. Train, Test, and Mapping CSVs are now clean and actionable.")