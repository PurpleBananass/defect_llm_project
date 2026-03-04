import os
import natsort
import json
from pathlib import Path
from git import Repo

def build_automated_tag_map(original_dir="../data/original_dataset", repos_dir="../repos"):
    original_path = Path(original_dir)
    repos_path = Path(repos_dir)
    tag_map = {}

    # 1. Identify all projects based on the original CSV filenames
    # Assumes filename format: project-version.csv (e.g., activemq-5.0.0.csv)
    csv_files = list(original_path.glob("*.csv"))
    project_groups = {}
    
    for csv in csv_files:
        name_parts = csv.stem.split('-')
        project = name_parts[0]
        version = "-".join(name_parts[1:])
        if project not in project_groups:
            project_groups[project] = []
        project_groups[project].append(version)

    # 2. Match the releases to the @i indexing used in prepare_release_dataset()
    for project, versions in project_groups.items():
        # natsort ensures 5.2.0 comes before 5.10.0
        sorted_versions = natsort.natsorted(versions)
        
        # In your preprocess, releases[0] is train, releases[1] is test
        # So for index @i, the test set version is sorted_versions[i + 1]
        
        repo_dir = repos_path / project
        if not repo_dir.exists():
            print(f"Skipping {project}: Repo not found at {repo_dir}")
            continue
            
        repo = Repo(repo_dir)
        repo_tags = [t.name for t in repo.tags]

        for i in range(len(sorted_versions) - 1):
            target_version = sorted_versions[i + 1] # This is the version used for testing
            key = f"{project}@{i}"
            
            # Logic to find the best matching tag
            best_tag = None
            # Priority 1: Exact match
            if target_version in repo_tags:
                best_tag = target_version
            # Priority 2: Version string is inside a tag (e.g., 'v1.3.0' or 'activemq-1.3.0')
            else:
                matches = [t for t in repo_tags if target_version in t]
                if matches:
                    best_tag = min(matches, key=len) # Take shortest match to avoid RC/Beta tags if possible

            if best_tag:
                tag_map[key] = best_tag
                print(f"Mapped {key} -> Git Tag: {best_tag}")
            else:
                print(f"Warning: Could not find a Git tag for {project} version {target_version}")

    with open("resolved_tags.json", "w") as f:
        json.dump(tag_map, f, indent=4)
    return tag_map

if __name__ == "__main__":
    build_automated_tag_map()