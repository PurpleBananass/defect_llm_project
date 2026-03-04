import os
import pandas as pd
from git import Repo

import json

# Load the automatically generated map
with open("resolved_tags.json", "r") as f:
    GIT_TAG_MAP = json.load(f)

# Then use it inside your loop:
tag = GIT_TAG_MAP.get(project_release) # project_release is e.g., 'wicket@1'
if tag:
    repo.git.checkout(tag)

def get_java_file_content(repo_path, tag_name, file_identifier):
    try:
        repo = Repo(repo_path)
        # Check out the specific historical release
        repo.git.checkout(tag_name)
        
        # Convert classname (org.apache...) to file path if necessary
        # Depending on the dataset, you might need to search the repo
        if not file_identifier.endswith('.java'):
            file_path = file_identifier.replace('.', '/') + '.java'
        else:
            file_path = file_identifier

        # Search for the file in the repository tree
        for root, dirs, files in os.walk(repo_path):
            if file_path.split('/')[-1] in files:
                full_path = os.path.join(root, file_path.split('/')[-1])
                with open(full_path, 'r', encoding='utf-8') as f:
                    return f.read()
        return None
    except Exception as e:
        print(f"Error accessing {file_identifier} at tag {tag_name}: {e}")
        return None

def extract_all_source_codes():
    # Assuming your DeFlip output has columns: Project, Release, File, Target_Metrics
    df = pd.read_csv("../data/deflip_outputs/deflip_results.csv")
    
    extracted_data = []
    
    for _, row in df.iterrows():
        project = row['Project'].lower()
        release = row['Release']
        file_id = row['File']
        
        repo_path = os.path.join("../repos", project)
        git_tag = TAG_MAP.get(f"{project}-{release}", release) 
        
        source_code = get_java_file_content(repo_path, git_tag, file_id)
        
        if source_code:
            extracted_data.append({
                'project': project,
                'file_id': file_id,
                'source_code': source_code,
                'deflip_constraints': row['Target_Metrics'] # e.g., "CountLineCode: 120 -> 95"
            })
            print(f"Success: Extracted {file_id}")
        else:
            print(f"Failed: Could not locate {file_id}")

    # Save the consolidated data for the LLM
    pd.DataFrame(extracted_data).to_csv("../data/llm_input_data.csv", index=False)

if __name__ == "__main__":
    extract_all_source_codes()