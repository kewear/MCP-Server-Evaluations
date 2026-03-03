"""
Step 2: Convert agent threads to evaluation data and run all Foundry evaluators.
Reads test_run_results.json from Step 1, converts with AIAgentConverter,
then runs Pure Tool + Quality + Safety evaluators.

Usage:
    python 02_convert_and_evaluate.py
"""

import os
import json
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
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

# --- Setup ---
credential = DefaultAzureCredential()

project_client = AIProjectClient(
    endpoint=os.environ["AZURE_AI_PROJECT"],
    credential=credential,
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
