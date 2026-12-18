import json
import time

from researchpilot.intelligence.model_factory import build_chat_model
from researchpilot.intelligence.verification import (
    verify_answer_semantically,
)


llm = build_chat_model(
    provider="huggingface",
    model="Qwen/Qwen2.5-3B-Instruct",
)

question = "How does LoRA reduce trainable parameters?"

evidence = """
[1] LoRA freezes pretrained model weights and learns
low-rank updates represented by smaller trainable matrices,
reducing the number of trainable parameters.
"""

cases = [
    {
        "name": "Correct answer",
        "answer": (
            "LoRA freezes pretrained weights and learns "
            "smaller low-rank weight updates, reducing "
            "trainable parameters [1]."
        ),
        "expected": True,
    },
    {
        "name": "Contradictory answer",
        "answer": (
            "LoRA updates every pretrained model parameter "
            "during fine-tuning [1]."
        ),
        "expected": False,
    },
    {
        "name": "Incomplete answer",
        "answer": "LoRA is a fine-tuning technique [1].",
        "expected": False,
    },
    {
        "name": "Unsupported claim",
        "answer": (
            "LoRA guarantees 100% model accuracy "
            "on every downstream task [1]."
        ),
        "expected": False,
    },
]

correct = 0

for case in cases:
    start = time.perf_counter()

    result = verify_answer_semantically(
        llm,
        question,
        case["answer"],
        evidence,
    )

    latency = time.perf_counter() - start

    matched = (
        result["error"] is None
        and result["passed"] == case["expected"]
    )
    correct += int(matched)

    print("=" * 60)
    print("Case:", case["name"])
    print("Answer:", case["answer"])
    print("Expected:", case["expected"])
    print("Result:", json.dumps(result, indent=2))
    print("Correct decision:", matched)
    print(f"Latency: {latency:.2f} seconds")

print("=" * 60)
print(f"Verifier accuracy: {correct}/{len(cases)}")