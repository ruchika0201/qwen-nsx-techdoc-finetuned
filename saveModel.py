import os
import shutil
from huggingface_hub import snapshot_download

# Your model repo
repo_id = "ruchika0201/nsx-finetuned"

# Download (this just ensures it exists in cache)
cached_model_path = snapshot_download(repo_id=repo_id)

# Target folder in your current working directory
target_dir = os.path.join(os.getcwd(), "nsx_model_universal")

# Remove existing folder if already present
if os.path.exists(target_dir):
    shutil.rmtree(target_dir)

# Create target directory
os.makedirs(target_dir, exist_ok=True)

# Copy all files from cache to target folder
for item in os.listdir(cached_model_path):
    src = os.path.join(cached_model_path, item)
    dst = os.path.join(target_dir, item)

    if os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)

print(f"✅ Model successfully copied to: {target_dir}")