import gradio as gr
import numpy as np
from PIL import Image
from util import classify_image, load_saved_artifacts
import os
import base64
import mimetypes

load_saved_artifacts()


def predict(uploaded_file):
    if uploaded_file is None:
        return {"No Face Found": 1.0}

    if isinstance(uploaded_file, np.ndarray):
        image_array = uploaded_file
    else:
        try:
            image = Image.open(uploaded_file.name if hasattr(uploaded_file, "name") else uploaded_file)
            image = image.convert("RGB")
            image_array = np.array(image)
        except Exception:
            return {"No Face Found": 1.0}

    if image_array.ndim == 3 and image_array.shape[2] == 4:
        image_array = image_array[:, :, :3]

    result = classify_image(image_base64_data=image_array)

    if not result:
        return {"No Face Found": 1.0}

    prediction = result[0]
    label = prediction["class"]
    score = prediction["class_probability"][prediction["class_dictionary"][label]]
    return {label: round(score, 2)}


app = gr.Interface(
    fn=predict,
    inputs=gr.File(label="Upload Image"),
    outputs=gr.Label(num_top_classes=5),
    title="Celebrity Face Classifier",
    description="Upload a sports celebrity image and get the model prediction.",
)


SAMPLE_IMAGES = [
    ("images/messi.jpeg", "Lionel Messi"),
    ("images/sharapova.jpeg", "Maria Sharapova"),
    ("images/federer.jpeg", "Roger Federer"),
    ("images/serena.jpeg", "Serena Williams"),
    ("images/virat.jpeg", "Virat Kohli"),
]


def build_blocks():
    with gr.Blocks() as demo:
        gr.Markdown("""
        # Celebrity Face Classifier
        Upload an image and get an instant prediction.
        """)

        # sample cards as a single horizontal strip (flex, scrollable)
        base_dir = os.path.dirname(__file__)
        html_cards = []
        for path, label in SAMPLE_IMAGES:
            src = path
            # if path points to a local file, embed as data URI so Gradio can render it reliably
            local_path = os.path.join(base_dir, path) if not (path.startswith("http://") or path.startswith("https://")) else None
            if local_path and os.path.exists(local_path):
                mime = mimetypes.guess_type(local_path)[0] or "image/jpeg"
                try:
                    with open(local_path, "rb") as f:
                        b = f.read()
                    b64 = base64.b64encode(b).decode("ascii")
                    src = f"data:{mime};base64,{b64}"
                except Exception:
                    # fallback to original path if embed fails
                    src = path

            card_html = f'''
            <div style="min-width:220px; flex:0 0 auto; background: #0f1720; border-radius:12px; padding:12px; color:#fff;">
                <img src="{src}" style="width:100%; height:160px; object-fit:cover; border-radius:8px; display:block;" />
                <div style="padding-top:10px">
                    <strong style="font-size:16px">{label}</strong>
                    <div style="color:#bfc7ca; font-size:13px">Supported subject</div>
                </div>
            </div>
            '''
            html_cards.append(card_html)

        sample_strip_html = '<div style="display:flex; gap:18px; overflow-x:auto; padding:6px 4px;">' + '\n'.join(html_cards) + '</div>'
        gr.HTML(value=sample_strip_html)

        with gr.Row():
            with gr.Column(scale=6):
                file_input = gr.File(label="Upload Image")
                predict_btn = gr.Button("Classify image")
            with gr.Column(scale=6):
                output = gr.Label(num_top_classes=5)

        predict_btn.click(fn=predict, inputs=[file_input], outputs=[output])

    return demo


if __name__ == "__main__":
    demo = build_blocks()
    demo.launch()
