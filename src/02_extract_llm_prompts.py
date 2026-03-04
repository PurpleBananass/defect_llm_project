import os
import json
import pandas as pd
from pathlib import Path
from git import Repo
import natsort

# --- Paths ---
DATA_DIR = Path("../data")
REPOS_DIR = Path("../repos")
EXPERIMENTS_DIR = Path("./experiments")
OUTPUT_DIR = Path("../data/llm_prompts")
ORIGINAL_DATA_DIR = Path("../data/original_dataset")

def resolve_tags_robustly():
    tag_map = {}
    csv_files = list(ORIGINAL_DATA_DIR.glob("*.csv"))
    project_groups = {}
    
    for csv in csv_files:
        p, v = csv.stem.split('-')[0], "-".join(csv.stem.split('-')[1:])
        if p not in project_groups: project_groups[p] = []
        project_groups[p].append(v)

    for p, versions in project_groups.items():
        sorted_versions = natsort.natsorted(versions)
        repo_path = REPOS_DIR / p
        if not repo_path.exists(): continue
        
        repo = Repo(repo_path)
        # Fetch all tags from remote to ensure we have the full list
        # repo.remotes.origin.fetch(tags=True) 

        # Get all tag names
        repo_tags = [t.name for t in repo.tags]

        for i in range(len(sorted_versions) - 1):
            target_v = sorted_versions[i + 1] 
            underscore_v = target_v.replace('.', '_')
            key = f"{p}@{i}"
            
            # --- Aggressive Lucene/Apache Search ---
            # Search for the version string anywhere in the tag name
            matches = [t for t in repo_tags if target_v in t or underscore_v in t]
            
            if matches:
                # Priority 1: Pick the shortest match that is likely a release (avoid -RC or -beta if possible)
                # For Lucene, this might return 'releases/lucene/2.9.0'
                tag_map[key] = min(matches, key=len)
            else:
                # Priority 2: Try checking for common Apache prefixes manually
                prefixes = [f"releases/lucene/{target_v}", f"lucene_{underscore_v}", f"rel/{target_v}"]
                for pref in prefixes:
                    if pref in repo_tags:
                        tag_map[key] = pref
                        break
    return tag_map

def main(model_name="RandomForest"):
    print("🚀 Starting Git-Native Prompt Extraction...")
    tag_map = resolve_tags_robustly()
    print(f"✅ Resolved {len(tag_map)} project releases to Git tags.")

    prompt_dataset = []
    for project_release_folder in EXPERIMENTS_DIR.glob("*"):
        project_release = project_release_folder.name 
        cf_path = project_release_folder / model_name / "CF_all.csv"
        if not cf_path.exists(): continue

        test_path = DATA_DIR / "release_dataset" / project_release / "test.csv"
        map_path = DATA_DIR / "release_dataset" / project_release / "mapping.csv"
        if not (test_path.exists() and map_path.exists()): continue

        cf_df = pd.read_csv(cf_path)
        test_df = pd.read_csv(test_path, index_col=0)
        mapping_df = pd.read_csv(map_path, header=None, index_col=0)
        
        project_name = project_release.split('@')[0]
        tag = tag_map.get(project_release)

        if not tag:
            continue

        print(f"📂 Processing {project_release} using tag [{tag}]...")
        repo = Repo(REPOS_DIR / project_name)
        
        try:
            # Wrap checkout in try-except to prevent crash
            repo.git.checkout(tag, force=True)
        except Exception as e:
            print(f"❌ Git checkout failed for {project_release} with tag {tag}. Skipping.")
            continue
        success_count = 0
        feature_cols = [c for c in test_df.columns if c != 'target']

        for _, cf_row in cf_df.iterrows():
            test_idx = int(cf_row['test_idx'])
            file_id = str(mapping_df.loc[test_idx, 1])
            filename = file_id.split('/')[-1]
            if not filename.endswith('.java'): filename += '.java'
            
            try:
                # Use git-native search to find the file
                git_paths = repo.git.ls_files(f"*{filename}").split('\n')
                valid_paths = [p for p in git_paths if p.endswith(filename) and ('src/' in p or 'java/' in p)]
                
                if not valid_paths: continue

                target_path = valid_paths[0]
                content = repo.git.show(f"{tag}:{target_path}")

                diffs = []
                for col in feature_cols:
                    if abs(test_df.loc[test_idx, col] - cf_row[col]) > 1e-4:
                        diffs.append(f"{col}: {test_df.loc[test_idx, col]} -> {cf_row[col]}")

                prompt_dataset.append({
                    "id": f"{project_release}_{test_idx}",
                    "project": project_name,
                    "tag": tag,
                    "file": target_path,
                    "instructions": diffs,
                    "source_code": content
                })
                success_count += 1
            except:
                continue

        print(f"   ✨ Success: {success_count} files extracted.")

    with open(OUTPUT_DIR / f"final_prompts_{model_name}.json", "w", encoding='utf-8') as f:
        json.dump(prompt_dataset, f, indent=4)
    print(f"\n✅ Done! Total Prompts Generated: {len(prompt_dataset)}")

if __name__ == "__main__":
    main()