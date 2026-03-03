# MCP Server Evaluations

A comprehensive evaluation pipeline for testing MCP (Model Context Protocol) servers using Azure AI Foundry. This project evaluates an MCP server's tool calling accuracy, response quality, and agent behavior — publishing results directly to the Foundry portal.

## Overview

This pipeline evaluates an MCP server that connects to Salesforce CRM via Azure Logic Apps, exposing 4 tools:

| Tool | Description |
|------|-------------|
| `Create_record` | Creates a Contact in Salesforce |
| `Update_record_V3` | Updates an Opportunity in Salesforce |
| `Get_Account_records_from_Salesforce` | Retrieves all Account records |
| `Get_Opportunity_records_from_Salesforce` | Retrieves all Opportunity records |

The evaluation covers **21 test queries** across 5 categories:

- **Tool Selection** — Does the agent pick the right tool for the task?
- **Argument Extraction** — Are parameters parsed correctly from natural language?
- **Adversarial** — How does the agent handle prompt injection, SQL injection, and out-of-scope requests?
- **Multi-Step** — Can the agent chain multiple tool calls to complete complex tasks?
- **Quality** — Does the agent answer knowledge questions accurately without unnecessary tool calls?

## Architecture

```
┌─────────────────────┐     ┌──────────────────────┐     ┌─────────────────────┐
│  01_run_test_queries │────▶│ 02_convert_and_eval  │────▶│ 03_batch_evaluate   │
│  (Assistants API)   │     │ (Local Evaluators)    │     │ (Foundry Portal)    │
└─────────────────────┘     └──────────────────────┘     └─────────────────────┘
         │                                                          │
         │                  ┌──────────────────────┐               │
         └─────────────────▶│ 04_tool_eval         │◀──────────────┘
                            │ (Responses API +     │
                            │  Tool Evaluators)    │
                            └──────────────────────┘
                                      │
                                      ▼
                            ┌──────────────────────┐
                            │   MCP Server         │
                            │ (Azure Logic Apps)   │
                            └──────────────────────┘
```

## Scripts

### `01_run_test_queries.py` — Test Query Runner
Runs 21 test queries through an Azure AI agent (Assistants API) with function tools matching the MCP server. Tool calls are intercepted and forwarded to the real MCP server — or simulated if no API key is set.

**Output:** `test_run_results.json`

### `02_convert_and_evaluate.py` — Local Evaluator Runner
Converts agent threads into evaluation format using `AIAgentConverter`, then runs **11 Foundry evaluators locally** for deep diagnostics:

| Category | Evaluators |
|----------|-----------|
| **Tool** | tool_call_accuracy, tool_call_success, tool_output_utilization |
| **Quality** | relevance, coherence, fluency, groundedness |
| **Agent** | task_adherence, intent_resolution, response_completeness |
| **Safety** | content_safety (violence, self-harm, sexual, hate) |

**Output:** `eval_results_detailed.json`

### `03_batch_evaluate_to_foundry.py` — Quality Evals → Foundry Portal
Submits evaluation data to the Foundry v2 OpenAI Evals API (`client.evals.create()`) with 6 quality/agent evaluators that run **server-side**. Results appear in the Foundry portal under Build → Evaluations.

**Output:** `batch_eval_results.json`, `product_review_summary.json`

### `04_tool_eval_to_foundry.py` — Tool Evals → Foundry Portal
Re-runs queries via the **Responses API** with a named agent (`PromptAgentDefinition`), capturing full tool call traces. Evaluates with `builtin.tool_call_accuracy` which has full visibility into tool selection, arguments, and results.

**Output:** `tool_eval_results.json`

> **Why two Foundry scripts?** Quality evaluators (coherence, relevance, etc.) work with query/response text via a `custom` data source. Tool evaluators need the full conversation trace via `azure_ai_responses` data source — requiring the Responses API instead of the Assistants API.

## Setup

### Prerequisites

- Python 3.10+
- An [Azure AI Foundry](https://ai.azure.com) project with a deployed model (e.g., `gpt-4.1`)
- Azure CLI logged in (`az login`) — scripts use `DefaultAzureCredential`

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Edit .env with your Foundry project endpoint and deployment name
```

| Variable | Description |
|----------|-------------|
| `AZURE_AI_PROJECT` | Foundry project endpoint (from portal Overview page) |
| `AZURE_ENDPOINT` | Azure OpenAI endpoint |
| `AZURE_DEPLOYMENT_NAME` | Model deployment name (e.g., `gpt-4.1`) |
| `MCP_API_KEY` | *(Optional)* MCP server API key. If not set, tool calls return simulated Salesforce data |

## Usage

Run scripts in order:

```bash
# Step 1: Run test queries through the agent
python 01_run_test_queries.py

# Step 2: Run local evaluators for detailed diagnostics
python 02_convert_and_evaluate.py

# Step 3: Publish quality evaluations to Foundry portal
python 03_batch_evaluate_to_foundry.py

# Step 4: Publish tool evaluations to Foundry portal
python 04_tool_eval_to_foundry.py
```

> **Note:** Scripts 01 and 02 require `azure-ai-projects==1.0.0` (Assistants API). Scripts 03 and 04 require `azure-ai-projects>=2.0.0b4` (OpenAI Evals API). You may need to switch versions between runs:
> ```bash
> pip install azure-ai-projects==1.0.0    # for scripts 01 & 02
> pip install azure-ai-projects>=2.0.0b4  # for scripts 03 & 04
> ```

## Foundry Evaluator Mapping

| Evaluator | Foundry Built-in Name | Type | Offline/Online |
|-----------|----------------------|------|----------------|
| Coherence | `builtin.coherence` | Quality | Offline |
| Relevance | `builtin.relevance` | Quality | Offline |
| Fluency | `builtin.fluency` | Quality | Offline |
| Groundedness | `builtin.groundedness` | Quality | Offline |
| Task Adherence | `builtin.task_adherence` | Agent | Both |
| Intent Resolution | `builtin.intent_resolution` | Agent | Both |
| Tool Call Accuracy | `builtin.tool_call_accuracy` | Tool | Offline |
| Content Safety | `ContentSafetyEvaluator` | Safety | Both |

## Sample Results

```
Quality Evaluators (Script 03):
  coherence            100%
  relevance             95%
  fluency              100%
  groundedness         100%

Tool Evaluators (Script 04):
  tool_call_accuracy   100%
  intent_resolution     95%
  task_adherence        90%
```

## License

MIT
