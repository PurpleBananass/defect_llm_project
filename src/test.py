import pandas as pd
test_df = pd.read_csv("../data/release_dataset/wicket@1/test.csv")
print(f"Total files in test: {len(test_df)}")
print(f"Actual defective files (Ground Truth): {len(test_df[test_df['target'] == True])}")

# If 'Actual defective files' is low, the problem is in PREPROCESSING.
# If 'Actual defective files' is high but 'TP' is low, the problem is MODEL TRAINING/RECALL.