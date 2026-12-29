from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from .config import CLASS_NAMES
from .rag import RAGServiceError, _llm, ask_question
from .services import (format_prediction, generate_array, pil_to_array,
                       predict_array)

SYSTEM = (
    "You are a Fashion-MNIST assistant. Choose the tools needed for the request. "
    "Use classify_uploaded_image when the user refers to an uploaded image. "
    "Use generate_and_classify when the user wants an image generated. "
    "Use ask_knowledge_base for questions about classes, clothing or why "
    "classes are confused. Never answer from your own knowledge."
)
ORDER = {"classify_uploaded_image": 0, "generate_and_classify": 0,
         "ask_knowledge_base": 1}



def make_tools(ctx):
    @tool
    def classify_uploaded_image() -> str:
        """Classify the uploaded image with the SVM and the CNN."""
        if ctx["upload"] is None:
            return "No image was uploaded."
        ctx["pred"] = predict_array(pil_to_array(ctx["upload"], ctx["invert"]))
        return format_prediction(ctx["pred"])

    def generate_and_classify(class_name: str) -> str:
        if class_name not in CLASS_NAMES:
            return f"Unknown class '{class_name}'. Choose from: {CLASS_NAMES}"
        arr = generate_array(class_name)
        ctx["generated"] = arr
        ctx["pred"] = predict_array(arr)
        return (f"Requested class: {class_name}\n" + format_prediction(ctx["pred"]))

    generate_and_classify.__doc__ = (
        "Generate an image of a clothing class and classify it. "
        "class_name must be one of: " + ", ".join(CLASS_NAMES) + "."
    )
    generate_and_classify = tool(generate_and_classify)

    @tool
    def ask_knowledge_base(question: str) -> str:
        """Answer a fashion/domain question from the knowledge base (RAG)."""
        if ctx["pred"]:
            question += f" (Context: the image was classified as {ctx['pred']['cnn']})"
        return ask_question(question)

    return [classify_uploaded_image, generate_and_classify, ask_knowledge_base]

def run_assistant(text, image, invert=False):
    ctx = {"upload": image, "invert": invert, "pred": None, "generated": None}
    tools = make_tools(ctx)
    by_name = {t.name: t for t in tools}
    text = (text or "").strip()

    if not text and image is None:
        return "Please enter a request or upload an image.", None, []
    if not text:
        calls = [("classify_uploaded_image", {})]
    else:
        hint = " [An image is uploaded.]" if image is not None else ""
        try:
            msg = _llm.bind_tools(tools).invoke(
                [SystemMessage(SYSTEM), HumanMessage(text + hint)])
        except Exception as error:
            return f"Could not reach the language model: {error}", None, []
        calls = [(c["name"], c["args"]) for c in msg.tool_calls]
        if not calls:
            calls = [("ask_knowledge_base", {"question": text})]

    calls.sort(key=lambda c: ORDER.get(c[0], 9))
    outputs, used = [], []
    for name, args in calls:
        if name not in by_name:
            continue
        used.append(name)
        try:
            outputs.append(by_name[name].invoke(args))
        except RAGServiceError as error:
            outputs.append(f"Tool error ({name}): {error}")
    return "\n\n".join(outputs), ctx["generated"], used