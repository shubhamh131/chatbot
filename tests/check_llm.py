from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.generation.llm import generate_response


def main() -> None:
    prompt = "Explain what machine learning is in two sentences."
    answer = generate_response(prompt)

    if not isinstance(answer, str) or not answer.strip():
        raise AssertionError("generate_response() must return a non-empty string")

    print(answer)
    print("LLM response check passed.")


if __name__ == "__main__":
    main()
