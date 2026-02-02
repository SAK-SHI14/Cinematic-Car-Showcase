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

[![](https://huggingface.co/datasets/huggingface/badges/resolve/main/deploy-to-spaces-lg.svg)](https://huggingface.co/new-space?template=gradio)

# 🏎️ CarWan: Cinematic Showcase

**Powered by Wan2.1-T2V-1.3B | The Ultimate Automotive Branding Tool**

CarWan is a specialized video generation tool designed for automotive enthusiasts, designers, and marketers. It uses state-of-the-art AI to create cinematic, commercial-grade videos of any car model or concept.

## 🌟 Pro Features
- **Industry Ready Controls**:
    - **Negative Prompt**: Exclude unwanted elements (e.g., "blurry", "cartoon").
    - **Guidance Scale**: Precise control over prompt adherence.
    - **Inference Steps**: Adjustable quality vs. speed.
    - **Seed Control**: Reproducible results for commercial campaigns.
- **Cinematic Branding**: Automatically applies professional lighting and camera angles.
- **Global Car Database**: Generate videos for real-world models or custom concepts.

## 🎨 Design
- **Dark Mode**: Sleek, professional interface.
- **Glassmorphism UI**: modern translucent panels.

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
