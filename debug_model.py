import torch
import diffusers
import sys
import os

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

log_file = open("error.log", "w", encoding="utf-8")
sys.stdout = log_file
sys.stderr = log_file

print(f"Python version: {sys.version}")
print(f"Torch version: {torch.__version__}")
print(f"Diffusers version: {diffusers.__version__}")

try:
    import sentencepiece
    print("sentencepiece is installed")
except ImportError:
    print("sentencepiece is NOT installed")

print(f"Attempting to load {MODEL_ID}...")

try:
    # Try loading with low_cpu_mem_usage=False to see if that helps 
    # (though typically True is better, sometimes device map issues happen)
    pipe = diffusers.WanPipeline.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch.float32
    )
    print("Success!")
except Exception as e:
    print(f"\nCRITICAL ERROR:\n{e}")
    import traceback
    traceback.print_exc()

log_file.close()
