import os
from huggingface_hub import HfApi, create_repo, upload_file, upload_folder

# Configuration
SPACE_NAME = "carwan-showcase"  # You can change this
SPACE_USERNAME = "SAKSHI-SHI14" # inferred from previous conversations, or we can fetch it
SDK = "gradio"

def deploy():
    try:
        api = HfApi()
        
        # 1. Get User Info (confirms login)
        user = api.whoami()
        print(f"Debug User Info: {user}")
        username = user['name']
        print(f"✅ Logged in as: {username}")
        
        repo_id = f"{username}/{SPACE_NAME}"
        
        # 2. Create Space (if it doesn't exist)
        print(f"Creating Space: {repo_id}...")
        try:
            create_repo(
                repo_id=repo_id,
                repo_type="space",
                space_sdk=SDK,
                exist_ok=True
            )
            print(f"✅ Space created/found: https://huggingface.co/spaces/{repo_id}")
        except Exception as e:
            print(f"❌ Error creating space: {e}")
            return

        # 3. Create README.md with Metadata (Crucial for Spaces)
        readme_content = f"""---
title: CarWan Cinematic Showcase
emoji: 🏎️
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
---

# 🏎️ CarWan: Cinematic Showcase
Powered by Wan2.1 and Diffusers.
"""
        with open("README_SPACE.md", "w", encoding="utf-8") as f:
            f.write(readme_content)

        # 4. Upload Files
        print("Uploading files...")
        files_to_upload = ["app.py", "requirements.txt"]
        
        # Upload README.md as README.md
        print(f"Uploading README.md...")
        api.upload_file(
            path_or_fileobj="README_SPACE.md",
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="space"
        )

        for file in files_to_upload:
            print(f"Uploading {file}...")
            api.upload_file(
                path_or_fileobj=file,
                path_in_repo=file,
                repo_id=repo_id,
                repo_type="space"
            )
            
        print("\n🎉 Deployment Complete!")
        print(f"👉 Application running at: https://huggingface.co/spaces/{repo_id}")
        
    except Exception as e:
        print(f"\n❌ Deployment Failed: {e}")
        import traceback
        traceback.print_exc()
        print("Tip: Ensure you are logged in with 'huggingface-cli login' or have HF_TOKEN set.")

if __name__ == "__main__":
    deploy()
