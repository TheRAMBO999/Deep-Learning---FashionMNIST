import gradio as gr

from .agent import run_assistant
from .config import CLASS_NAMES
from .rag import RAGServiceError, ask_question
from .services import (
    format_prediction,
    generate_array,
    pil_to_array,
    predict_array,
)


def assistant(text, image, invert):
    answer, generated, used = run_assistant(text, image, invert)
    return answer, generated, ", ".join(used)


def classify_image(image, invert):
    if image is None:
        raise gr.Error("Please upload an image.")
    prediction = predict_array(pil_to_array(image, invert))
    return format_prediction(prediction)


def generate_image(class_name):
    array = generate_array(class_name)
    prediction = predict_array(array)
    prompt = f"Class: {class_name}"
    return prompt, array, format_prediction(prediction)


def answer_question(question):
    try:
        return ask_question(question)
    except (RAGServiceError, ValueError) as error:
        raise gr.Error(str(error)) from error


with gr.Blocks() as demo:
    gr.Markdown("# Fashion-MNIST Intelligent Multimodal Assistant")

    with gr.Tab("Assistant"):
        gr.Markdown(
            "Enter a request and/or upload an image. The assistant selects the "
            "tools (classification, generation, knowledge base) itself."
        )
        assistant_text = gr.Textbox(
            label="Request",
            placeholder=(
                "e.g. Classify this image and explain why it could be "
                "confused with a coat"
            ),
        )
        assistant_image = gr.Image(type="pil", label="Optional image")
        assistant_invert = gr.Checkbox(label="Invert image (light background)")
        assistant_button = gr.Button("Run")
        assistant_answer = gr.Textbox(label="Answer", lines=8)
        assistant_generated = gr.Image(label="Generated image")
        assistant_tools = gr.Textbox(label="Tools used")
        assistant_button.click(
            assistant,
            inputs=[assistant_text, assistant_image, assistant_invert],
            outputs=[assistant_answer, assistant_generated, assistant_tools],
        )

    with gr.Tab("Image Classification"):
        input_image = gr.Image(type="pil", label="Upload Fashion Image")
        invert_box = gr.Checkbox(label="Invert image (light background)")
        classify_button = gr.Button("Classify Image")
        classification_output = gr.Textbox(
            label="Classification Results", lines=5
        )
        classify_button.click(
            classify_image,
            inputs=[input_image, invert_box],
            outputs=classification_output,
        )

    with gr.Tab("Image Generation"):
        class_dropdown = gr.Dropdown(
            choices=CLASS_NAMES,
            value="Sneaker",
            label="Select Fashion Class",
        )
        generate_button = gr.Button("Generate and Classify")
        prompt_output = gr.Textbox(label="Generation prompt")
        generated_output = gr.Image(label="Generated Image")
        generated_prediction = gr.Textbox(label="Predictions", lines=5)
        generate_button.click(
            generate_image,
            inputs=class_dropdown,
            outputs=[prompt_output, generated_output, generated_prediction],
        )

    with gr.Tab("RAG Question Answering"):
        question_input = gr.Textbox(label="Ask a Fashion Question")
        ask_button = gr.Button("Ask")
        answer_output = gr.Textbox(label="LLM Answer", lines=8)
        ask_button.click(
            answer_question,
            inputs=question_input,
            outputs=answer_output,
        )


if __name__ == "__main__":
    demo.launch()