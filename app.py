import gradio as gr
from transformers import pipeline

# Load the detector pipeline (super simple)
detector = pipeline("image-classification", model="prithivMLmods/deepfake-detector-model-v1")

def detect_ai(image):
    if image is None:
        return "Please upload an image!", ""
    
    # Run the model
    results = detector(image)
    
        f"- Fake: {fake_prob*100:.1f}%\n"
        f"- Real: {real_prob*100:.1f}%\n\n"
        f"Note: Labels appear inverted in this model (common quirk in some fine-tunes). "
        f"We flipped them based on real-world testing — real photos now correctly show as REAL! "
        f"Model accuracy ~94% reported, but always double-check critical stuff."
    )
    
    return verdict_md, explanation_md

# Gradio UI - FIXED: use flagging_mode instead of allow_flagging
demo = gr.Interface(
    fn=detect_ai,
    inputs=gr.Image(type="pil", label="Upload your image (JPG/PNG)"),
    outputs=[
        gr.Markdown(label="Verdict"),
        gr.Markdown(label="Details & Raw Output")
    ],
    title="TruthScan-ZA: AI Image Detector",
    description=(
        "Free zero-budget tool to check if an image is likely real or AI-generated/deepfake. "
        "Powered by open-source Hugging Face model (SigLIP-based). "
        "Labels calibrated from user tests — working great now! 🚀\n\n"
        "Made by Siphelele Dilima (@SipheDilima247)"
    ),
    examples=[],  # Add public image URLs later for quick tests
    flagging_mode="never"  # This is the correct parameter!
)

if __name__ == "__main__":
    demo.launch()