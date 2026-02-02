from huggingface_hub import list_repo_files
import sys

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"

print(f"Listing files for {MODEL_ID}...")
try:
    files = list_repo_files(MODEL_ID)
    for f in files:
        print(f)
except Exception as e:
    print(f"Error listing files: {e}")
