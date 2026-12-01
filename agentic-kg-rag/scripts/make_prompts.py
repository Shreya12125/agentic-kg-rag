"""
Export the prompt templates used by the systems, verbatim, for the thesis appendix.

    python -m scripts.make_prompts   # writes thesis/generated/prompts/*.txt
"""

from pathlib import Path

from agents.nodes import generate
from data import kg_hotpotqa

OUT = Path(__file__).resolve().parent.parent / "thesis" / "generated" / "prompts"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("generation", generate._PROMPT_TEMPLATE), ("closed_book", generate._CLOSED_BOOK_TEMPLATE),
                       ("extraction", kg_hotpotqa._EXTRACTION_PROMPT)):
        (OUT / f"{name}.txt").write_text(text + "\n")
    print(f"prompts -> {OUT}")


if __name__ == "__main__":
    main()
