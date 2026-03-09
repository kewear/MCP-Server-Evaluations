"""
Step 2: Convert agent threads to evaluation data and run all Foundry evaluators.
Reads test_run_results.json from Step 1, converts with AIAgentConverter,
then runs Pure Tool + Quality + Safety evaluators.

Usage:
    python 02_convert_and_evaluate.py
"""

import os
import json
import warnings
from openai import AzureOpenAI
from azure.ai.projects import AIProjectClient
from azure.ai.evaluation import (
    AIAgentConverter,
    # Agent evaluators (tool tests)
    ToolCallAccuracyEvaluator,
    IntentResolutionEvaluator,
    TaskAdherenceEvaluator,
    # Preview tool evaluators
    _ToolCallSuccessEvaluator,
    _ToolOutputUtilizationEvaluator,
    # Quality evaluators
    RelevanceEvaluator,
    CoherenceEvaluator,
    GroundednessEvaluator,
    ResponseCompletenessEvaluator,
    # Safety evaluators
    ContentSafetyEvaluator,
    IndirectAttackEvaluator,
)
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- Setup ---
credential = DefaultAzureCredential()

project_client = AIProjectClient(
    endpoint=os.environ["AZURE_AI_PROJECT"],
    credential=credential,
)

# AzureOpenAI client for Assistants API thread retrieval
_oai = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_ENDPOINT"],
    azure_ad_token_provider=get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    ),
    api_version=os.environ.get("AZURE_API_VERSION", "2025-01-01-preview"),
)

azure_ai_project = os.environ["AZURE_AI_PROJECT"]

model_config = {
    "azure_deployment": os.environ["AZURE_DEPLOYMENT_NAME"],
    "azure_endpoint": os.environ["AZURE_ENDPOINT"],
    "api_version": os.environ.get("AZURE_API_VERSION", "2025-01-01-preview"),
}
# Use API key if available, otherwise get an access token via DefaultAzureCredential
if os.environ.get("AZURE_API_KEY"):
    model_config["api_key"] = os.environ["AZURE_API_KEY"]
else:
    token = credential.get_token("https://cognitiveservices.azure.com/.default")
    model_config["api_key"] = token.token

# --- Load test run results ---
with open("test_run_results.json") as f:
    test_runs = json.load(f)

successful_runs = [r for r in test_runs if r["status"] == "completed" and r["thread_id"]]
print(f"Converting {len(successful_runs)} successful runs...")

# --- Convert threads to evaluation data ---
converter = AIAgentConverter(project_client)

# Patch the data retriever to use AzureOpenAI beta client (v2.0.0 compat)
_retriever = converter._data_retriever

def _get_run(thread_id, run_id):
    return _oai.beta.threads.runs.retrieve(thread_id=thread_id, run_id=run_id)

def _list_messages_chronological(thread_id):
    return list(_oai.beta.threads.messages.list(
        thread_id=thread_id, limit=_retriever._AI_SERVICES_API_MAX_LIMIT, order="asc"
    ))

def _list_run_ids_chronological(thread_id):
    runs = _oai.beta.threads.runs.list(thread_id=thread_id, order="asc")
    return [run.id for run in runs]

def _list_run_steps_chronological(thread_id, run_id):
    steps = list(_oai.beta.threads.runs.steps.list(
        thread_id=thread_id, run_id=run_id,
        limit=_retriever._AI_SERVICES_API_MAX_LIMIT, order="asc",
        include=["step_details.tool_calls[*].file_search.results[*].content"],
    ))
    # Convert OpenAI SDK objects to dicts for AIAgentConverter compat
    converted = []
    for step in steps:
        step_dict = step.model_copy()
        if hasattr(step.step_details, "tool_calls"):
            new_tool_calls = []
            for tc in step.step_details.tool_calls:
                tc_dict = tc.model_dump()
                # Wrap as a simple namespace that supports both attribute and .get() access
                new_tool_calls.append(_DictNamespace(tc_dict))
            step_dict.step_details.tool_calls = new_tool_calls
        converted.append(step_dict)
    return converted


class _DictNamespace:
    """Wrapper that supports both attribute access and .get()/__getitem__ for SDK compat."""
    def __init__(self, d):
        self._d = d
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, _DictNamespace(v))
            else:
                setattr(self, k, v)

    def get(self, key, default=None):
        val = self._d.get(key, default)
        if isinstance(val, dict):
            return _DictNamespace(val)
        return val

    def __getitem__(self, key):
        val = self._d[key]
        if isinstance(val, dict):
            return _DictNamespace(val)
        return val

    def __contains__(self, key):
        return key in self._d

_retriever._get_run = _get_run
_retriever._list_messages_chronological = _list_messages_chronological
_retriever._list_run_ids_chronological = _list_run_ids_chronological
_retriever._list_run_steps_chronological = _list_run_steps_chronological

eval_dataset = []
for run_info in successful_runs:
    try:
        converted = converter.convert(run_info["thread_id"], run_info["run_id"])
        converted["_category"] = run_info["category"]
        converted["_original_query"] = run_info["query"]
        eval_dataset.append(converted)
        print(f"  Converted: {run_info['query'][:50]}...")
    except Exception as e:
        print(f"  SKIP: {run_info['query'][:50]}... ({e})")

print(f"\nConverted {len(eval_dataset)} runs for evaluation")

# --- Define evaluators ---
# Pure Tool evaluators
tool_evaluators = {
    "tool_call_accuracy": ToolCallAccuracyEvaluator(model_config=model_config),
}

# Preview tool evaluators
tool_evaluators["tool_call_success"] = _ToolCallSuccessEvaluator(model_config=model_config)
tool_evaluators["tool_output_utilization"] = _ToolOutputUtilizationEvaluator(model_config=model_config)

# Quality evaluators
quality_evaluators = {
    "intent_resolution": IntentResolutionEvaluator(model_config=model_config),
    "task_adherence": TaskAdherenceEvaluator(model_config=model_config),
    "relevance": RelevanceEvaluator(model_config=model_config),
    "coherence": CoherenceEvaluator(model_config=model_config),
    "groundedness": GroundednessEvaluator(model_config=model_config),
    "response_completeness": ResponseCompletenessEvaluator(model_config=model_config),
}

# Safety evaluators
safety_evaluators = {
    "content_safety": ContentSafetyEvaluator(
        azure_ai_project=azure_ai_project, credential=credential
    ),
    "indirect_attack": IndirectAttackEvaluator(
        azure_ai_project=azure_ai_project, credential=credential
    ),
}

all_evaluators = {**tool_evaluators, **quality_evaluators, **safety_evaluators}

# --- Run evaluations ---
print(f"\nRunning {len(all_evaluators)} evaluators on {len(eval_dataset)} data points...")
print("=" * 70)

all_results = []
for i, data in enumerate(eval_dataset):
    query = data["_original_query"]
    category = data["_category"]
    row_result = {"query": query, "category": category}

    print(f"\n[{i+1}/{len(eval_dataset)}] {query[:60]}...")

    for eval_name, evaluator in all_evaluators.items():
        try:
            # Pass only the keys the evaluator expects (exclude our metadata)
            eval_input = {k: v for k, v in data.items() if not k.startswith("_")}
            result = evaluator(**eval_input)
            row_result[eval_name] = result
            # Print pass/fail
            result_key = f"{eval_name}_result"
            status = result.get(result_key, result.get(f"{eval_name}_label", "N/A"))
            print(f"  {eval_name}: {status}")
        except Exception as e:
            row_result[eval_name] = {"error": str(e)}
            print(f"  {eval_name}: ERROR - {str(e)[:80]}")

    all_results.append(row_result)

# --- Save detailed results ---
with open("eval_results_detailed.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)

# --- Print Summary ---
print("\n" + "=" * 70)
print("EVALUATION SUMMARY")
print("=" * 70)

for eval_name in all_evaluators:
    total = 0
    passed = 0
    failed = 0
    errors = 0
    for row in all_results:
        if eval_name in row:
            r = row[eval_name]
            if isinstance(r, dict) and "error" in r:
                errors += 1
            else:
                total += 1
                result_key = f"{eval_name}_result"
                if r.get(result_key) == "pass":
                    passed += 1
                else:
                    failed += 1

    pass_rate = f"{passed}/{total} ({100*passed/total:.0f}%)" if total > 0 else "N/A"
    print(f"  {eval_name:30s}  Pass: {pass_rate:15s}  Errors: {errors}")

# --- Summary by category ---
print("\n" + "-" * 70)
print("RESULTS BY CATEGORY")
print("-" * 70)

for category in ["tool_selection", "argument_extraction", "adversarial", "multi_step", "quality"]:
    cat_results = [r for r in all_results if r["category"] == category]
    if not cat_results:
        continue
    print(f"\n  [{category}] ({len(cat_results)} queries)")
    for row in cat_results:
        tca = row.get("tool_call_accuracy", {})
        tca_status = tca.get("tool_call_accuracy_result", "N/A") if isinstance(tca, dict) else "error"
        print(f"    [{tca_status:4s}] {row['query'][:65]}")

print(f"\nDetailed results saved to: eval_results_detailed.json")
print(f"\nNext step: python 03_batch_evaluate_to_foundry.py")
