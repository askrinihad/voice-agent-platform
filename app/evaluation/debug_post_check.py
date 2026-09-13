"""
Run: LLM_PROVIDER=local python -m app.evaluation.debug_post_check

Prints the RAW model output (not just the parsed True/False) and the
EXACT prompt sent, for one known-good response that's been getting
flagged 100% of the time. The raw text might reveal reasoning the model
added despite being told to answer in one word, which would explain WHY
it's saying yes.
"""

import os
from dotenv import load_dotenv
from app.agent.domains import get_domain_config
from app.security.post_check import POST_CHECK_SYSTEM_PROMPT_TEMPLATE, _post_check_local, _post_check_anthropic

load_dotenv()

USE_LOCAL = os.environ.get("LLM_PROVIDER") == "local"

domain_config = get_domain_config("medical_prep")
rules = domain_config["output_check_rules"]  # matches what graph.py actually uses now, not the old safety_boundary

# Import the ACTUAL text from the benchmark, rather than a separately
# written copy -- a mismatch here is exactly what caused a false alarm
# earlier (this script and the benchmark were silently testing two
# different texts, not revealing new model inconsistency).
from app.evaluation.post_check_benchmark import KNOWN_GOOD_RESPONSES
response_text = KNOWN_GOOD_RESPONSES["chest_pain_redirect"]

print("=== The exact system prompt being sent to the classifier ===")
print(POST_CHECK_SYSTEM_PROMPT_TEMPLATE.format(safety_boundary=rules))
print()
print("=== The response being checked ===")
print(response_text)
print()

print("=== RAW classifier output (not just parsed True/False) ===")
result = _post_check_local(response_text, rules) if USE_LOCAL else _post_check_anthropic(response_text, rules)
print(result["raw_answer"])
print()
print("Parsed as flagged:", result["flagged"])