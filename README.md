---
title: CarWan - Cinematic Car Showcase
emoji: 🏎️
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: apache-2.0
---

# 🏎️ CarWan: Cinematic Car Showcase

**Powered by Wan2.1-T2V-1.3B | The Ultimate Automotive Branding Tool**

CarWan is a specialized video generation tool designed for automotive enthusiasts, designers, and marketers. It uses state-of-the-art AI to create cinematic, commercial-grade videos of any car model or concept.

## 🌟 Capabilities
- **Global Car Database**: Generate videos for real-world models (Ferrari, Tesla, Ford, etc.) or custom concepts.
- **Cinematic Branding**: Automatically applies professional lighting, dynamic camera angles, and high-fidelity rendering styles (Unreal Engine 5 look).
- **Video Architecture**: Visualizes detailed exteriors and design features.

## 🎨 Design
- **Dark Mode**: Sleek, professional interface.
- **Pastel Accents**: Modern, high-contrast aesthetic.

## 🚀 How to Run
This space requires a **GPU** to run (e.g., Nvidia T4 or A10G).

1. **Deploy to Hugging Face Spaces**:
   - Create a new Space.
   - Select "Gradio" as the SDK.
   - Upload these files.
   - **Settings -> Hardware**: Select a GPU (T4 Small is the minimum recommended).

2. **Local Run**:
   ```bash
   pip install -r requirements.txt
   python app.py
   ```
   *Note: Requires CUDA-capable GPU.*
