from huggingface_hub import HfApi
import json

try:
    api = HfApi()
    user = api.whoami()
    print("User Info:")
    print(json.dumps(user, indent=2))
except Exception as e:
    print(f"Error: {e}")
