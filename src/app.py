import gradio as gr
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image
from skimage.feature import hog

from .config import CLASS_NAMES, LATENT_DIM, MODEL_DIR
from .rag import RAGServiceError, ask_question


svm_model = joblib.load(MODEL_DIR / "svm_model.pkl")
cnn_model = tf.keras.models.load_model(MODEL_DIR / "cnn_model.keras")
decoder = tf.keras.models.load_model(MODEL_DIR / "cvae_decoder.keras")


def classify_image(image):
    image = image.convert("L").resize((28, 28))
    image_array = np.array(image)

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    svm_prediction = svm_model.predict(features.reshape(1, -1))[0]

    probabilities = cnn_model.predict(
        image_array.reshape(1, 28, 28, 1),
        verbose=0,
    )[0]
    cnn_prediction = int(np.argmax(probabilities))
    disagreement = ""
    if svm_prediction != cnn_prediction:
        disagreement = (
            "\nWarning: SVM and CNN disagree; treat this prediction as uncertain."
        )

    return (
        f"SVM Prediction: {CLASS_NAMES[svm_prediction]}\n"
        f"CNN Prediction: {CLASS_NAMES[cnn_prediction]}\n"
        f"CNN Confidence: {probabilities[cnn_prediction]:.2%}"
        f"{disagreement}"
    )


def generate_image(class_name):
    class_id = CLASS_NAMES.index(class_name)
    noise = np.random.normal(size=(1, LATENT_DIM)).astype("float32")
    label = tf.keras.utils.to_categorical([class_id], 10).astype("float32")
    generated = decoder.predict([noise, label], verbose=0)
    return (generated[0, :, :, 0] * 255).astype("uint8")


def answer_question(question):
    try:
        return ask_question(question)
    except RAGServiceError as error:
        raise gr.Error(str(error)) from error


with gr.Blocks() as demo:
    gr.Markdown("# Fashion-MNIST Intelligent Multimodal Assistant")

    with gr.Tab("Image Classification"):
        input_image = gr.Image(type="pil", label="Upload Fashion Image")
        classify_button = gr.Button("Classify Image")
        classification_output = gr.Textbox(label="Classification Results")
        classify_button.click(
            classify_image,
            inputs=input_image,
            outputs=classification_output,
        )

    with gr.Tab("Image Generation"):
        class_dropdown = gr.Dropdown(
            choices=CLASS_NAMES,
            value="Sneaker",
            label="Select Fashion Class",
        )
        generate_button = gr.Button("Generate Image")
        generated_output = gr.Image(label="Generated Image")
        generate_button.click(
            generate_image,
            inputs=class_dropdown,
            outputs=generated_output,
        )

    with gr.Tab("RAG Question Answering"):
        question_input = gr.Textbox(label="Ask a Fashion Question")
        ask_button = gr.Button("Ask")
        answer_output = gr.Textbox(label="LLM Answer", lines=6)
        ask_button.click(
            answer_question,
            inputs=question_input,
            outputs=answer_output,
        )


if __name__ == "__main__":
    demo.launch()
