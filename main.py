import sys
import os
import json
import re
import pandas as pd
import mlflow
from datetime import datetime
from crewai import Crew, Process
from agents import create_store_locator_agent
from tasks import create_tasks
from telemetry import setup_mlflow

# Fix Windows console encoding — CrewAI outputs emoji that cp1252 can't handle
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_store_data(crew_output: str) -> list[dict]:
    """
    Extracts a JSON array from the crew's final output string.
    Handles cases where the LLM wraps the JSON in prose text.
    """
    # Try to find JSON array after "DATA:" marker (task 4 format)
    data_match = re.search(r'DATA:\s*(\[.*\])', crew_output, re.DOTALL)
    if data_match:
        try:
            return json.loads(data_match.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback: find any JSON array in the output
    array_match = re.search(r'\[.*\]', crew_output, re.DOTALL)
    if array_match:
        try:
            return json.loads(array_match.group())
        except json.JSONDecodeError:
            pass

    # Fallback: try parsing entire output as JSON
    try:
        data = json.loads(crew_output.strip())
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("stores", "data", "results", "lojas"):
                if key in data and isinstance(data[key], list):
                    return data[key]
    except json.JSONDecodeError:
        pass

    print("[WARNING] Could not parse structured JSON from crew output.")
    return []


def save_results(stores: list[dict], brand_name: str) -> tuple[str, str | None]:
    """
    Saves store data to CSV and optionally Excel.
    Returns (csv_path, excel_path_or_None).
    """
    os.makedirs("output", exist_ok=True)

    safe_brand = re.sub(r'[^\w\s-]', '', brand_name).strip().replace(' ', '_').lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"output/stores_{safe_brand}_{timestamp}"

    df = pd.DataFrame(stores)

    # Enforce standard column order; fill missing columns with None
    columns = ["store_name", "address", "city", "state", "latitude", "longitude", "phone"]
    for col in columns:
        if col not in df.columns:
            df[col] = None
    df = df[columns]

    # CSV — utf-8-sig BOM so Excel opens it correctly
    csv_path = f"{base_name}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[OK] CSV saved: {csv_path}")

    # Excel (optional — requires openpyxl)
    excel_path = None
    try:
        excel_path = f"{base_name}.xlsx"
        df.to_excel(excel_path, index=False, engine="openpyxl")
        print(f"[OK] Excel saved: {excel_path}")
    except ImportError:
        print("[INFO] openpyxl not installed — skipping Excel export")

    return csv_path, excel_path


def run(brand_name: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  Store Locator Agent")
    print(f"  Brand: {brand_name}")
    print(f"{'=' * 60}\n")

    setup_mlflow()

    agent = create_store_locator_agent()
    tasks = create_tasks(brand_name, agent)

    crew = Crew(
        agents=[agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        token_limit=10000,
        max_rpm=25,
    )

    with mlflow.start_run(run_name=brand_name):
        mlflow.log_param("brand_name", brand_name)
        mlflow.log_param("llm_provider", os.getenv("LLM_PROVIDER", "ollama"))
        mlflow.log_param("tasks_count", len(tasks))

        result = crew.kickoff()

        # CrewOutput object — get string representation
        raw_output = result.raw if hasattr(result, "raw") else str(result)

        # Log token usage returned by Groq/LLM
        usage = getattr(result, "token_usage", None)
        if usage:
            metrics = {}
            for attr in (
                "total_tokens", "prompt_tokens", "completion_tokens",
                "successful_requests",
                "prompt_time", "completion_time", "total_time", "queue_time",
            ):
                val = getattr(usage, attr, None)
                if val is not None:
                    metrics[attr] = float(val)
            if metrics:
                mlflow.log_metrics(metrics)
                print(f"\n[TOKENS] {metrics}")

        stores = parse_store_data(raw_output)

        mlflow.log_metric("stores_found", len(stores))

        if stores:
            print(f"\n[FOUND] {len(stores)} store(s) for '{brand_name}'")
            csv_path, excel_path = save_results(stores, brand_name)
            mlflow.log_artifact(csv_path)
            if excel_path:
                mlflow.log_artifact(excel_path)
        else:
            mlflow.log_metric("stores_found", 0)
            print(f"\n[WARNING] No structured store data extracted for '{brand_name}'")
            os.makedirs("output", exist_ok=True)
            safe_brand = re.sub(r'[^\w\s-]', '', brand_name).strip().replace(' ', '_').lower()
            fallback_path = f"output/raw_{safe_brand}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(fallback_path, "w", encoding="utf-8") as f:
                f.write(raw_output)
            mlflow.log_artifact(fallback_path)
            print(f"[INFO] Raw output saved to: {fallback_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:   python main.py \"Brand Name\"")
        print("Example: python main.py \"Pague Menos\"")
        print("Example: python main.py \"Cacau Show\"")
        sys.exit(1)

    brand = " ".join(sys.argv[1:])
    run(brand)
