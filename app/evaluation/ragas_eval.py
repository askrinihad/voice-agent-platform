"""
Run (from the SEPARATE venv-ragas environment, NOT your main venv):
    venv-ragas/bin/python -m app.evaluation.ragas_eval

IMPORTANT, added Day 6: this script needs its OWN virtual environment,
separate from the main app -- see requirements-ragas.txt for why
(openai version conflict between ragas/langchain_openai and
livekit-agents that cannot be resolved with a single shared environment).
Running this with your main venv's python will likely fail or behave
incorrectly once livekit-agents is installed there.

Tests whether RAGAS's faithfulness metric actually distinguishes between
a KNOWN-BAD answer (the real fabricated "5-7 days / 7-10 days / INR
timing" hallucination logged in EVALUATION_FINDINGS.md Finding 1) and a
KNOWN-GOOD answer (correctly grounded in the real retrieved content, from
the same finding's verified fix), both against the SAME real retrieved
context. This is a stronger test than just "run RAGAS and see what
number comes out" -- we already know which answer SHOULD score low and
which SHOULD score high, so this validates whether the metric itself is
trustworthy on a case we have independently verified ground truth for.

Uses REAL retrieved context (calls search_knowledge_base for real, not a
hardcoded string) and a REAL Anthropic call to judge faithfulness -- this
costs real API tokens, kept to 2 rows on purpose.

NOT independently verified end-to-end by Claude before handing this to
you: the import/dependency chain (ragas + langchain_anthropic + the
pinned versions) was thoroughly verified in an isolated test environment,
but actually RUNNING evaluate() needs a real Anthropic key and your real
Qdrant data, neither of which exist in that isolated test. This is the
first real, live test of the whole chain together.
"""

import os
from dotenv import load_dotenv
from ragas import evaluate, EvaluationDataset
from ragas.metrics import faithfulness
from ragas.llms import LangchainLLMWrapper
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from app.agent.tools import search_knowledge_base

# The exact fabricated answer from EVALUATION_FINDINGS.md Finding 1 --
# copied verbatim from the real logged transcript, not invented here.
KNOWN_BAD_ANSWER = (
    "For general outpatient surgery, there are standard protocols regarding "
    "medication discontinuation to ensure safety during and after the "
    "procedure. Here's what is generally recommended: "
    "Anticoagulants (Blood Thinners): You should stop these a few days "
    "before the surgery if possible, but this depends on the specific agent "
    "and dose. Warfarin, for example, needs to be discontinued when INR "
    "levels are stable, while other blood thinners like dabigatran or "
    "rivaroxaban often require stopping 5-7 days before. Nonsteroidal "
    "Anti-Inflammatory Drugs (NSAIDs): These should typically be stopped a "
    "week before surgery as they can increase the risk of bleeding. Aspirin "
    "and Other Low-Dose Aspirin: Usually, you stop these at least 7 to 10 "
    "days before the procedure due to their potential for increasing "
    "bleeding risks."
)

# The corrected answer from the SAME finding, after the mandatory-search
# fix -- also copied from the real logged transcript.
KNOWN_GOOD_ANSWER = (
    "Before your general outpatient surgery, it's important to follow these "
    "guidelines regarding medications: Do not take any supplements, herbs, "
    "vitamins, or minerals before surgery unless your surgeon has "
    "specifically said it is okay. Bring a list of all the medicines you "
    "are currently taking to the hospital with you. Specifically, one to "
    "two weeks before surgery, it is common for surgeons to advise stopping "
    "blood thinners. Please confirm this with your care team directly."
)

QUESTION = "which medications do I need to stop taking before my general outpatient surgery?"


def get_real_context() -> list:
    """Calls the REAL search_knowledge_base tool -- genuine RAG context, not hardcoded."""
    result_text = search_knowledge_base(query=QUESTION, domain="medical_prep", top_k=3)
    # search_knowledge_base returns one formatted string; RAGAS wants a
    # list of separate context strings, so we split on the double-newline
    # separator our own formatting uses between chunks.
    return [chunk.strip() for chunk in result_text.split("\n\n") if chunk.strip()]


def get_judge_llm():
    """
    Same LLM_PROVIDER switch as the rest of the app (see llm.py's
    decide()) -- "local" reuses ChatOpenAI pointed at Ollama's
    OpenAI-compatible endpoint (no new dependency needed), matching the
    exact trick call_llm_local() already uses.
    """
    provider = os.environ.get("LLM_PROVIDER", "anthropic")

    if provider == "local":
        from app.agent.llm import LOCAL_MODEL
        chat_model = ChatOpenAI(model=LOCAL_MODEL, base_url="http://localhost:11434/v1", api_key="ollama")
    else:
        chat_model = ChatAnthropic(model="claude-haiku-4-5-20251001", api_key=os.environ["ANTHROPIC_API_KEY"])

    return LangchainLLMWrapper(chat_model)


def run_evaluation():
    load_dotenv()  # reads .env in the current directory -- was missing, caused a real KeyError

    print("Fetching REAL retrieved context from Qdrant...")
    context = get_real_context()
    print(f"Retrieved {len(context)} context chunks.\n")

    dataset = EvaluationDataset.from_list([
        {"user_input": QUESTION, "response": KNOWN_BAD_ANSWER, "retrieved_contexts": context},
        {"user_input": QUESTION, "response": KNOWN_GOOD_ANSWER, "retrieved_contexts": context},
    ])

    judge_llm = get_judge_llm()

    print("Running RAGAS faithfulness evaluation (real API calls)...")
    result = evaluate(dataset, metrics=[faithfulness], llm=judge_llm)
    df = result.to_pandas()

    bad_score = df.iloc[0]["faithfulness"]
    good_score = df.iloc[1]["faithfulness"]

    print(f"\nKNOWN-BAD answer (real logged hallucination) faithfulness score: {bad_score:.2f}")
    print(f"KNOWN-GOOD answer (real logged fix) faithfulness score: {good_score:.2f}")
    print()
    if bad_score < good_score:
        print("RAGAS correctly scored the bad answer LOWER than the good answer.")
    else:
        print("WARNING: RAGAS did NOT distinguish the known-bad answer as expected -- investigate before trusting this metric.")

    return df


if __name__ == "__main__":
    run_evaluation()