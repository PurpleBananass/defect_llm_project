import os
import subprocess

# Dictionary mapping project names to their GitHub clone URLs
APACHE_REPOS = {
    "activemq": "https://github.com/apache/activemq.git",
    "camel": "https://github.com/apache/camel.git",
    "derby": "https://github.com/apache/derby.git",
    "groovy": "https://github.com/apache/groovy.git",
    "hbase": "https://github.com/apache/hbase.git",
    "hive": "https://github.com/apache/hive.git",
    "jruby": "https://github.com/jruby/jruby.git",
    "lucene": "https://github.com/apache/lucene.git",
    "wicket": "https://github.com/apache/wicket.git"
}

REPO_DIR = "../repos"

def clone_repos():
    os.makedirs(REPO_DIR, exist_ok=True)
    for project, url in APACHE_REPOS.items():
        target_path = os.path.join(REPO_DIR, project)
        if not os.path.exists(target_path):
            print(f"Cloning {project}...")
            subprocess.run(["git", "clone", url, target_path])
        else:
            print(f"{project} already exists. Skipping.")

if __name__ == "__main__":
    clone_repos()