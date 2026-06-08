
# Celebrity Face Classifier

A Gradio web app that classifies uploaded sports celebrity face images using OpenCV face detection, wavelet image features, and a trained scikit-learn model.

The app currently supports these classes:

- Lionel Messi
- Maria Sharapova
- Roger Federer
- Serena Williams
- Virat Kohli

## Demo

## 🌐 Live : https://huggingface.co/spaces/vinay1472/celebrity-face-classifier

Upload a face image in the Gradio interface and click **Classify image**. The app detects the face, extracts image features, and returns the predicted celebrity label with a confidence score.

## How It Works

1. The uploaded image is converted into an OpenCV-compatible format.
2. Haar cascade classifiers detect faces and eyes in the image.
3. The detected face is cropped and resized.
4. Wavelet features are extracted with PyWavelets.
5. Raw image features and wavelet features are combined.
6. A saved scikit-learn model predicts the celebrity class.

If no usable face is detected, the app returns `No Face Found`.

## Installation

Clone the repository and move into the project directory:

```bash
git clone <your-repository-url>
cd celebrity-face-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

Start the Gradio app:

```bash
python app.py
```

Open the local URL shown in the terminal, usually:

```text
http://127.0.0.1:7860
```

## Hugging Face Spaces Deployment

This repository is configured for Hugging Face Spaces with Gradio. The required Space metadata is included at the top of this README.

To deploy:

1. Create a new Hugging Face Space.
2. Select **Gradio** as the SDK.
3. Upload or push this repository.
4. Make sure `app.py`, `requirements.txt`, `artifacts/`, and `opencv/` are included.

## Model Artifacts

The app depends on these files:

- `artifacts/saved_model.pkl`
- `artifacts/class_dictionary.json`
- `opencv/haarcascades/haarcascade_frontalface_default.xml`
- `opencv/haarcascades/haarcascade_eye.xml`
- `opencv/haarcascades/haarcascade_eye_tree_eyeglasses.xml`

Do not delete these files unless you plan to retrain or reconfigure the classifier.

## Notes

- Best results come from clear front-facing images where the face is visible.
- Images with heavy blur, sunglasses, side angles, or multiple faces may reduce prediction quality.
- This project is intended for learning and demonstration, not production identity recognition.

## License

This project is licensed under the MIT License.
