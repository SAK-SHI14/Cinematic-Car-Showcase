import gradio as gr
import torch
from diffusers import WanPipeline
from diffusers.utils import export_to_video
import os
import random

# --- Configuration ---
# CORRECT Model ID for Diffusers
MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
ENABLE_CPU_OFFLOAD = True

# --- Check Hardware ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {device}")

# --- Load Model ---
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
            raise e # Re-raise to show in UI
    return pipe

# --- Generation Function ---
def generate_car_showcase(user_prompt, negative_prompt, guidance_scale, num_steps, seed):
    # Safety: seed
    if seed == -1:
        seed = random.randint(0, 2**32 - 1)
    
    generator = torch.Generator(device=device).manual_seed(seed)
    
    try:
        model = load_model()
    except Exception as e:
        return None, f"❌ System Error: Model failed to load. \nDetails: {str(e)}"
    
    # CONSTRAINT: Cinematic Injection
    base_prompt = (
        "Cinematic professional car commercial shot of "
        f"{user_prompt}. "
        "8k resolution, highly detailed car exterior, automotive design showcase, "
        "studio lighting, reflections, unreal engine 5 render, luxury, sleek, "
        "dynamic camera movement, 4k, photorealistic."
    )
    
    print(f"Generating with Seed: {seed}")
    print(f"Prompt: {base_prompt}")
    
    try:
        output = model(
            prompt=base_prompt,
            negative_prompt=negative_prompt,
            num_frames=81,
            guidance_scale=guidance_scale,
            num_inference_steps=num_steps,
            generator=generator
        ).frames[0] 
        
        output_path = f"output_car_{seed}.mp4"
        export_to_video(output, output_path, fps=15)
        
        return output_path, f"✅ Production Complete! \nSeed: {seed}"
    except Exception as e:
        return None, f"⚠️ Generation Error: {str(e)}"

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
.group, .form, .block, .accordion {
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
    font-size: 2.8em !important;
    margin-bottom: 0 !important;
}
h3 {
    color: #c7b8ea !important;
    text-align: center;
    font-weight: 300;
    letter-spacing: 2px;
    margin-top: 5px !important;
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
    font-size: 1.1em !important;
    padding: 12px !important;
}
button.primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(234, 184, 228, 0.4);
}

/* Labels */
label.block.label {
    color: #b8e4ea !important;
    font-weight: 500;
    margin-bottom: 8px;
}

/* Sliders */
input[type=range] {
    accent-color: #eab8e4;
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
            # Left Column: Inputs
            with gr.Column(scale=4):
                prompt_input = gr.Textbox(
                    label="✨ Design Your Vision", 
                    placeholder="Describe the car: 'Matte black Hypercar in Tokyo neon rain' or 'Vintage 1960s convertible on Italian coast'...",
                    lines=4
                )
                
                with gr.Accordion("⚙️ Professional Settings", open=False):
                    negative_prompt = gr.Textbox(
                        label="Negative Prompt (Exclude)",
                        value="low quality, blurry, distorted, cartoon, amateur, grainy",
                        placeholder="What to avoid..."
                    )
                    with gr.Row():
                        guidance_scale = gr.Slider(minimum=1.0, maximum=15.0, value=6.0, step=0.1, label="Guidance Scale (Adherence)")
                        num_steps = gr.Slider(minimum=20, maximum=100, value=50, step=1, label="Inference Steps (Quality)")
                    seed = gr.Number(label="Seed (-1 for Random)", value=-1, precision=0)

                generate_btn = gr.Button("🚀 Generate Cinematic Reel", variant="primary")
            
            # Right Column: Output
            with gr.Column(scale=6):
                video_output = gr.Video(label="Commercial Premiere", elem_classes="result-video")
                status_output = gr.Textbox(label="Production Status", interactive=False)
        
        with gr.Row():
             gr.Markdown("""
            ### 🌟 Premium Features
            - **Unreal Engine 5 Rendering Style**: Automatically injected into every prompt.
            - **Studio Lighting**: Optimized for car reflections and curves.
            - **Global Car Database**: Compatible with Diffusers pipeline.
            """, elem_classes="disclaimer")

    generate_btn.click(
        fn=generate_car_showcase,
        inputs=[prompt_input, negative_prompt, guidance_scale, num_steps, seed],
        outputs=[video_output, status_output]
    )

if __name__ == "__main__":
    app.launch()
