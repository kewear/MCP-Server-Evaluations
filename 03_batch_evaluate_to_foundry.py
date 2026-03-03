"""
Step 3: Create evaluation in Foundry portal using the v2 OpenAI Evals API.
Uses client.evals.create() + client.evals.runs.create() so results appear
in the Foundry portal Evaluation dashboard.

Usage:
    python 03_batch_evaluate_to_foundry.py
"""

import os
import json
import time
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from openai.types.evals.create_eval_jsonl_run_data_source_param import (
    CreateEvalJSONLRunDataSourceParam,
    SourceFileContent,
    SourceFileContentContent,
)
from openai.types.eval_create_params import DataSourceConfigCustom
from dotenv import load_dotenv

load_dotenv()

# --- Setup ---
credential = DefaultAzureCredential()
project_client = AIProjectClient(
    endpoint=os.environ["AZURE_AI_PROJECT"],
    credential=credential,
)
oai = project_client.get_openai_client()
model_deployment = os.environ["AZURE_DEPLOYMENT_NAME"]

# --- Load test results and build inline data ---
with open("test_run_results.json") as f:
    test_runs = json.load(f)

successful_runs = [r for r in test_runs if r["status"] == "completed" and r["thread_id"]]

# Build items: each has query (user message) and response (assistant response)
items = []
for run_info in successful_runs:
    items.append({
        "query": run_info["query"],
        "response": run_info["response_preview"],
        "category": run_info["category"],
    })

print(f"Prepared {len(items)} items for evaluation")

# --- Define evaluation schema ---
data_source_config = DataSourceConfigCustom({
    "type": "custom",
    "item_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "response": {"type": "string"},
            "category": {"type": "string"},
        },
        "required": ["query", "response"],
    },
    "include_sample_schema": False,
})

# --- Define testing criteria using built-in Foundry evaluators ---
testing_criteria = [
    {
        "type": "azure_ai_evaluator",
        "name": "coherence",
        "evaluator_name": "builtin.coherence",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "relevance",
        "evaluator_name": "builtin.relevance",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "fluency",
        "evaluator_name": "builtin.fluency",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "groundedness",
        "evaluator_name": "builtin.groundedness",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "task_adherence",
        "evaluator_name": "builtin.task_adherence",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "intent_resolution",
        "evaluator_name": "builtin.intent_resolution",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
]

# --- Create the evaluation ---
eval_name = "MCP-Server-SalesManagement-Eval"
print(f"\nCreating evaluation: {eval_name}")
print(f"  Model: {model_deployment}")
print(f"  Criteria: {len(testing_criteria)} evaluators")

eval_obj = oai.evals.create(
    name=eval_name,
    data_source_config=data_source_config,
    testing_criteria=testing_criteria,
)
print(f"  Eval created (id: {eval_obj.id})")

# --- Create a run with inline data ---
print(f"\nCreating evaluation run with {len(items)} items...")

eval_run = oai.evals.runs.create(
    eval_id=eval_obj.id,
    name="mcp-server-eval-run",
    metadata={
        "server": "ZavaSalesManagementMCPServer",
        "agent": "SalesManagementAgent-Eval",
        "model": model_deployment,
        "total_queries": str(len(items)),
    },
    data_source=CreateEvalJSONLRunDataSourceParam(
        type="jsonl",
        source=SourceFileContent(
            type="file_content",
            content=[SourceFileContentContent(item=item) for item in items],
        ),
    ),
)
print(f"  Run created (id: {eval_run.id})")

# --- Poll for completion ---
print("\nWaiting for evaluation to complete...")
while True:
    run = oai.evals.runs.retrieve(run_id=eval_run.id, eval_id=eval_obj.id)
    print(f"  Status: {run.status}")

    if run.status in ("completed", "failed"):
        break
    time.sleep(5)

# --- Print results ---
print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

if run.status == "completed":
    # Get output items
    output_items = list(
        oai.evals.runs.output_items.list(run_id=run.id, eval_id=eval_obj.id)
    )
    print(f"\nResults: {len(output_items)} items evaluated")

    # Count pass/fail per criterion
    criteria_stats = {}
    for item in output_items:
        for result in item.results:
            name = result.name
            if name not in criteria_stats:
                criteria_stats[name] = {"pass": 0, "fail": 0, "error": 0}
            if result.passed:
                criteria_stats[name]["pass"] += 1
            else:
                criteria_stats[name]["fail"] += 1

    print("\nResults by evaluator:")
    for name, stats in criteria_stats.items():
        total = stats["pass"] + stats["fail"]
        rate = stats["pass"] / total * 100 if total > 0 else 0
        print(f"  {name:25s}  Pass: {stats['pass']}/{total} ({rate:.0f}%)")

    # Report URL
    if run.report_url:
        print(f"\n🔗 Foundry Report URL: {run.report_url}")
        print("   Share this URL in your product review!")
    else:
        print("\n⚠️  No report_url returned.")

    # Save results
    results_data = {
        "eval_id": eval_obj.id,
        "run_id": run.id,
        "status": run.status,
        "report_url": run.report_url,
        "criteria_stats": criteria_stats,
        "items_count": len(output_items),
    }
else:
    print(f"\n❌ Evaluation failed: {run.status}")
    results_data = {
        "eval_id": eval_obj.id,
        "run_id": run.id,
        "status": run.status,
        "error": str(run.error) if hasattr(run, "error") else "Unknown error",
    }

# --- Save results ---
with open("batch_eval_results.json", "w") as f:
    json.dump(results_data, f, indent=2, default=str)

# --- Product review summary ---
summary = {
    "server": "ZavaSalesManagementMCPServer",
    "agent": "SalesManagementAgent",
    "model": model_deployment,
    "total_queries": len(items),
    "eval_id": eval_obj.id,
    "run_id": run.id,
    "report_url": run.report_url,
    "criteria_stats": criteria_stats if run.status == "completed" else {},
    "evaluation_categories": {
        "quality": ["coherence", "relevance", "fluency", "groundedness"],
        "agent": ["task_adherence", "intent_resolution"],
    },
}
with open("product_review_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(f"\nResults saved to: batch_eval_results.json")
print(f"Summary saved to: product_review_summary.json")
