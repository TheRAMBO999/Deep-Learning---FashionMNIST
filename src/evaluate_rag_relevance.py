"""Measure RAG distances for in-domain and unrelated questions.

Run from the repository root with Ollama running:
    python -m src.evaluate_rag_relevance
"""
from .rag import RAGServiceError, search_with_scores


TEST_QUESTIONS = {
    "relevant": [
        "How many images and classes does Fashion-MNIST contain?",
        "What test accuracy did the final CNN achieve?",
        "Which classes does the CNN confuse most often?",
        "Which hyperparameters were used by the best Optuna trial?",
        "What properties does cotton have?",
        "How does textile recycling work?",
        "What is textile printing?",
        "What types of textile fibers are there?",
    ],
    "unrelated": [
        "Who won the 2022 FIFA World Cup?",
        "What is the capital of Japan?",
        "How do I bake a chocolate cake?",
        "What is tomorrow's weather forecast in Porto?",
        "Explain general relativity.",
        "What is the current NVIDIA stock price?",
        "Which team won the 2024 UEFA Champions League?",
        "How do I calculate the area of a circle?",
    ],
}


def main():
    best_distances = {}

    for category, questions in TEST_QUESTIONS.items():
        print(f"\n{category.upper()} QUESTIONS")
        category_distances = []
        for question in questions:
            try:
                results = search_with_scores(question, k=4)
            except RAGServiceError as error:
                raise SystemExit(str(error)) from error
            if not results:
                raise RuntimeError(
                    f"No retrieval results for calibration question: {question}"
                )
            scores = [float(score) for _, score in results]
            category_distances.append(min(scores))

            print(f"\nQuestion: {question}")
            for (document, score) in results:
                source = document.metadata["source"]
                page = document.metadata.get("page")
                page_label = f", page {page}" if page is not None else ""
                print(f"  distance={float(score):.6f} | {source}{page_label}")
                excerpt = document.page_content[:180].replace("\n", " ")
                print(f"    {excerpt}")
        best_distances[category] = category_distances

    relevant_max = max(best_distances["relevant"])
    unrelated_min = min(best_distances["unrelated"])
    print("\nBEST-RESULT DISTANCE RANGES")
    print(
        f"Relevant: {min(best_distances['relevant']):.6f}"
        f" - {relevant_max:.6f}"
    )
    print(
        f"Unrelated: {unrelated_min:.6f}"
        f" - {max(best_distances['unrelated']):.6f}"
    )
    if relevant_max < unrelated_min:
        suggested = (relevant_max + unrelated_min) / 2
        print(
            "The sample sets do not overlap. Review the retrieved passages, "
            f"then consider RAG_MAX_DISTANCE={suggested:.6f}."
        )
    else:
        print(
            "The sample sets overlap; one distance cutoff cannot cleanly "
            "separate these questions. Add representative tests or accept "
            "a measured false-accept / false-reject tradeoff."
        )


if __name__ == "__main__":
    main()
