
import gradio as gr
import numpy as np
import joblib
import os

from PIL import Image, ImageOps
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "digit_model.joblib"

if not MODEL_PATH.exists():
    raise SystemExit(
        "Model not found. Place digit_model.joblib "
        "in the same directory as app.py."
    )

model = joblib.load(MODEL_PATH)



def preprocess(image, center=False):

    # Extract drawing from Gradio dictionary
    if isinstance(image, dict):
        image = image.get("composite")

    # Check for empty input
    if image is None:
        raise ValueError("Please draw or upload a digit.")

    # Convert NumPy array to PIL image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # Handle transparent backgrounds
    image = image.convert("RGBA")

    background = Image.new(
        "RGBA", image.size, "white"
    )

    image = Image.alpha_composite(
        background, image
    ).convert("L")

    # Convert image into NumPy array
    pixels = np.array(image, dtype=np.float32)

    # Reject blank images
    if np.ptp(pixels) < 15:
        raise ValueError(
            "The image is empty. Please draw a digit."
        )

    # Detect background using border pixels
    border = np.concatenate([
        pixels[0, :],
        pixels[-1, :],
        pixels[:, 0],
        pixels[:, -1]
    ])

    # Invert if background is white
    if np.median(border) > 127:
        image = ImageOps.invert(image)

    # Optional cropping and centering
    if center:

        pixels = np.array(image)

        mask = Image.fromarray(
            (pixels > 30).astype(np.uint8) * 255
        )

        bbox = mask.getbbox()

        if bbox is None:
            raise ValueError("No digit detected.")

        image = image.crop(bbox)

        # Preserve aspect ratio
        image.thumbnail(
            (20, 20),
            Image.Resampling.LANCZOS
        )

        canvas = Image.new("L", (28, 28), 0)

        x = (28 - image.width) // 2
        y = (28 - image.height) // 2

        canvas.paste(image, (x, y))

        image = canvas

    else:
        image = image.resize(
            (28, 28),
            Image.Resampling.LANCZOS
        )

    # Normalize pixels between 0 and 1
    image_array = np.array(
        image, dtype=np.float32
    ) / 255.0

    if image_array.max() < 0.05:
        raise ValueError("No visible digit detected.")

    # Flatten to 784 features
    return image_array.reshape(1, 784)



def predict_digit(image, center=False):

    try:

        processed = preprocess(image, center)

        probabilities = model.predict_proba(
            processed
        )[0]

        results = {
            str(digit): float(probability)
            for digit, probability in zip(
                model.classes_,
                probabilities
            )
        }

        return results, "Prediction successful!"

    except Exception as e:

        return None, f"Unable to predict: {e}"



def predict_uploaded(file, center=False):

    if file is None:
        return None, "Please upload an image."

    try:

        with Image.open(file) as image:

            image = ImageOps.exif_transpose(image)

            return predict_digit(image, center)

    except Exception:

        return None, (
            "Invalid image file. "
            "Please upload a valid PNG or JPG image."
        )




draw_interface = gr.Interface(

    fn=predict_digit,

    inputs=[
        gr.Sketchpad(
            type="pil",
            canvas_size=(280, 280),
            label="Draw a digit (0-9)"
        ),

        gr.Checkbox(
            value=False,
            label="Enable cropping and centering"
        )
    ],

    outputs=[
        gr.Label(
            num_top_classes=3,
            label="Top 3 Predictions"
        ),

        gr.Textbox(
            label="Status"
        )
    ],

    title="Handwritten Digit Recognition",

    description=(
        "Draw a single digit and click Submit "
        "to see the model's predictions."
    )
)




upload_interface = gr.Interface(

    fn=predict_uploaded,

    inputs=[
        gr.File(
            label="Upload a handwritten digit",
            type="filepath"
        ),

        gr.Checkbox(
            value=False,
            label="Enable cropping and centering"
        )
    ],

    outputs=[
        gr.Label(
            num_top_classes=3,
            label="Top 3 Predictions"
        ),

        gr.Textbox(
            label="Status"
        )
    ],

    title="Upload Digit Image"
)

app = gr.TabbedInterface(

    [draw_interface, upload_interface],

    ["Draw a Digit", "Upload an Image"],

    title="VisionAI | Handwritten Digit Recognizer"
)
if __name__ == "__main__":
    app.launch(share=True)
