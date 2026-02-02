import gradio as gr
import torch
from diffusers import WanPipeline
from diffusers.utils import export_to_video
import os

# --- Configuration ---
MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
ENABLE_CPU_OFFLOAD = True  # Set to True to save VRAM

# --- Check Hardware ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {device}")

if device == "cpu":
    print("WARNING: Running on CPU. Video generation will be extremely slow.")

# --- Load Model ---
# We use a global variable to load the model only once
pipe = None

def load_model():
    global pipe
    if pipe is None:
        try:
            print(f"Loading model {MODEL_ID}...")
            pipe = WanPipeline.from_pretrained(
                MODEL_ID, 
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            if ENABLE_CPU_OFFLOAD and device == "cuda":
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    return pipe

# --- Generation Function ---
def generate_car_showcase(user_prompt, num_frames=81):
    model = load_model()
    if model is None:
        return None, "Error: Model could not be loaded. Please check logs."
    
    # CONSTRAINT: Car Showcase & Branding
    base_prompt = (
        "Cinematic professional car commercial shot of "
        f"{user_prompt}. "
        "8k resolution, highly detailed car exterior, automotive design showcase, "
        "studio lighting, reflections, unreal engine 5 render, luxury, sleek, "
        "dynamic camera movement, 4k, photorealistic."
    )
    
    print(f"Generating video for prompt: {base_prompt}")
    
    try:
        output = model(
            prompt=base_prompt,
            num_frames=num_frames,
            guidance_scale=6.0,
            num_inference_steps=50
        ).frames[0] 
        
        output_path = "output_car_showcase.mp4"
        export_to_video(output, output_path, fps=15)
        
        return output_path, f"Generated cinematic showcase for: '{user_prompt}'"
    except Exception as e:
        return None, f"Error during generation: {str(e)}"

# --- Premium Custom CSS (Glassmorphism + Pastel Dark) ---
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700&display=swap');

body {
    background: radial-gradient(circle at top left, #1a1a2e, #000000);
    color: #e0e0e0;
    font-family: 'Outfit', sans-serif;
}

.gradio-container {
    background: transparent !important;
}

/* Glassmorphism Panels */
.group, .form, .block {
    background: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 16px !important;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
}

/* Headers */
h1 {
    background: linear-gradient(90deg, #eab8e4, #b8e4ea);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700;
    text-align: center;
    font-size: 2.5em !important;
}
h3 {
    color: #c7b8ea !important;
    text-align: center;
    font-weight: 300;
    letter-spacing: 1px;
}

/* Inputs */
textarea, input {
    background: rgba(0, 0, 0, 0.3) !important;
    border: 1px solid #b8e4ea !important;
    color: white !important;
    border-radius: 10px !important;
    transition: all 0.3s ease;
}
textarea:focus, input:focus {
    border-color: #eab8e4 !important;
    box-shadow: 0 0 15px rgba(234, 184, 228, 0.2);
}

/* Buttons */
button.primary {
    background: linear-gradient(135deg, #eab8e4 0%, #c7b8ea 100%) !important;
    color: #121212 !important;
    border: none !important;
    font-weight: 700;
    border-radius: 12px !important;
    transition: transform 0.2s, box-shadow 0.2s;
}
button.primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 20px rgba(234, 184, 228, 0.3);
}

/* Labels */
label.block.label {
    color: #b8e4ea !important;
    font-weight: 500;
    margin-bottom: 8px;
}

/* Video Output */
.result-video video {
    border: 2px solid #b8e4ea;
    border-radius: 12px;
    box-shadow: 0 0 30px rgba(184, 228, 234, 0.15);
}

/* Disclaimer */
.disclaimer {
    background: rgba(234, 184, 228, 0.1);
    padding: 15px;
    border-radius: 10px;
    border-left: 4px solid #eab8e4;
    color: #ffd1dc;
    margin-top: 20px;
}
"""

# --- Gradio Interface ---
with gr.Blocks(css=custom_css, theme=gr.themes.Base()) as app:
    with gr.Column(elem_id="main-col"):
        gr.Markdown("# 🏎️ CarWan: Cinematic Showcase")
        gr.Markdown("### Powered by Wan2.1 | The Future of Automotive Branding")
        
        with gr.Row():
            with gr.Column(scale=1):
                prompt_input = gr.Textbox(
                    label="✨ Design Your Vision", 
                    placeholder="Describe the car: 'Matte black Hypercar in Tokyo neon rain' or 'Vintage 1960s convertible on Italian coast'...",
                    lines=4
                )
                generate_btn = gr.Button("🚀 Generate Cinematic Reel", variant="primary")
            
            with gr.Column(scale=1):
                video_output = gr.Video(label="Commercial Premiere", elem_classes="result-video")
                status_output = gr.Textbox(label="Production Status", interactive=False)
        
        with gr.Row():
             gr.Markdown("""
            ### 🌟 Premium Features
            - **Unreal Engine 5 Rendering Style**
            - **Studio Lighting & Reflections**
            - **Global Car Database**
            """, elem_classes="disclaimer")

    generate_btn.click(
        fn=generate_car_showcase,
        inputs=[prompt_input],
        outputs=[video_output, status_output]
    )

if __name__ == "__main__":
    app.launch()
