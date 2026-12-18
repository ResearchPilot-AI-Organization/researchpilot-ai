"""Interactive human approval and revision demonstration."""

from uuid import uuid4

from langgraph.types import Command

from researchpilot.retrieval import (
    RetrievalConfig,
    get_retriever,
)
from researchpilot.intelligence.model_factory import build_chat_model
from researchpilot.retrieval.verified_generation import (
    answer_query_verified,
)
from researchpilot.graph.human_approval import (
    build_human_approval_graph,
)


def main():

    cfg = RetrievalConfig.from_env()
    retriever = get_retriever(cfg)

    llm = build_chat_model(
        provider="huggingface",
        model="Qwen/Qwen2.5-3B-Instruct",
    )

    question = input("Enter your research question: ").strip()

    if not question:
        print("A question is required.")
        return

    print("\nGenerating and verifying research answer...")

    response, trace = answer_query_verified(
        question, retriever, llm, cfg
    )

    graph = build_human_approval_graph(
        llm=llm,
        max_revisions=2,
        max_human_revisions=2,
    )

    config = {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }

    result = graph.invoke({
        "candidate": response.model_dump(mode="json"),
        "verification_status": trace["status"],
        "revision_count": trace.get("revision_count", 0),
        "human_revision_count": 0,
        "verification_history": trace.get(
            "verification_history", []
        ),
    }, config=config)

    while result.get("__interrupt__"):

        review = result["__interrupt__"][0].value

        print("\n" + "=" * 60)
        print("WORKFLOW PAUSED FOR HUMAN REVIEW")
        print("=" * 60)

        print("\nAutomated revisions:",
              result.get("revision_count", 0), "/ 2")

        print("Human revisions:",
              result.get("human_revision_count", 0), "/ 2")

        print("\nQUESTION:")
        print(review["question"])

        print("\nDRAFT ANSWER:")
        print(review["answer"])

        print("\nCITATIONS:")
        for citation in review["citations"]:
            print(citation.get("reference", citation))

        print("\nRETRIEVED EVIDENCE:")
        for passage in review["evidence"]:
            print(
                f"\n[{passage['marker']}] "
                f"{passage['title']}"
            )
            print(passage["text"])

        print("\n1. Approve")
        print("2. Reject")

        options = {
            "1": "approve",
            "2": "reject",
        }

        if result.get("human_revision_count", 0) < 2:
            print("3. Request changes")
            options["3"] = "request_changes"
        else:
            print("Human revision limit reached.")

        choice = input("Your decision: ").strip()

        while choice not in options:
            choice = input("Enter a valid option: ").strip()

        action = options[choice]
        feedback = ""

        if action != "approve":
            feedback = input("Enter your feedback: ").strip()

        while action == "request_changes" and not feedback:
            feedback = input(
                "Revision feedback is required: "
            ).strip()

        if action == "request_changes":
            print("\nRevising and verifying answer...")

        result = graph.invoke(
            Command(resume={
                "action": action,
                "feedback": feedback,
            }),
            config=config,
        )

    print("\n" + "=" * 60)
    print("WORKFLOW COMPLETED")
    print("=" * 60)

    print("Review status:", result["review_status"])
    print("Automated revisions:",
          result.get("revision_count", 0))
    print("Human revisions:",
          result.get("human_revision_count", 0))

    if result.get("final_response"):
        print("\nAPPROVED FINAL ANSWER:")
        print(result["final_response"]["answer"])
    else:
        print("\nAnswer withheld.")

    if result.get("revision_error"):
        print("Revision error:", result["revision_error"])


if __name__ == "__main__":
    main()