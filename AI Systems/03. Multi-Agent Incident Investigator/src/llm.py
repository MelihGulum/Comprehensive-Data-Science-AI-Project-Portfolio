import os
import time
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from src.db import log_call
from src.runtime import run_id_var, incident_id_var, agent_var

load_dotenv()

def structured(prompt: str, schema: type[BaseModel]):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Put it in .env.")

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key)
    started = time.perf_counter()

    try:
        response = client.interactions.create(
            model=model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": schema.model_json_schema(),
            },
        )
        latency = (time.perf_counter() - started) * 1000

        # Interactions usage metadata can evolve across SDK versions.
        usage = getattr(response, "usage", None) or getattr(response, "usage_metadata", None)
        input_tokens = (
            getattr(usage, "input_tokens", None)
            or getattr(usage, "prompt_token_count", None)
            or 0
        ) if usage else 0
        output_tokens = (
            getattr(usage, "output_tokens", None)
            or getattr(usage, "candidates_token_count", None)
            or 0
        ) if usage else 0

        log_call(
            run_id_var.get(), incident_id_var.get(), agent_var.get(),
            model, int(input_tokens), int(output_tokens), latency, True, None
        )
        return schema.model_validate_json(response.output_text)

    except Exception as exc:
        latency = (time.perf_counter() - started) * 1000
        log_call(
            run_id_var.get(), incident_id_var.get(), agent_var.get(),
            model, 0, 0, latency, False, str(exc)
        )
        raise
