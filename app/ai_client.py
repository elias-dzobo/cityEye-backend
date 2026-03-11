import base64
import json
import re
from typing import Any

import httpx

from .config import get_settings


class AIIntegrationError(RuntimeError):
    pass


def _extract_json(content: str) -> dict[str, Any]:
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise AIIntegrationError("Model response did not contain valid JSON.")

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise AIIntegrationError("Failed to parse JSON from model response.") from exc


def _chat_completion(messages: list[dict[str, Any]]) -> str:
    settings = get_settings()
    if not settings.openai_api_key:
        raise AIIntegrationError("OPENAI_API_KEY is not configured.")

    url = f"{settings.openai_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openai_vision_model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=45.0)
    except httpx.HTTPError as exc:
        raise AIIntegrationError(f"AI request failed: {exc}") from exc

    if response.status_code >= 400:
        raise AIIntegrationError(
            f"AI request failed with status {response.status_code}: {response.text[:300]}"
        )

    data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AIIntegrationError("Unexpected AI response format for chat completion.") from exc


def analyze_issue_with_ai(
    description: str | None,
    image_url: str | None,
    image_bytes: bytes | None,
    image_mime_type: str | None,
) -> dict[str, str]:
    prompt = (
        "Analyze the civic infrastructure issue and return strict JSON with keys: "
        "issue_type, severity, department, summary, visual_signature. "
        "Allowed severity: low, medium, high, critical. "
        "Use one issue_type from: pothole, water leak, broken streetlight, garbage overflow, "
        "fallen tree, road damage, vandalism, other. "
        "Use one department from: Roads, Water, Electricity, Sanitation, Parks, Public Safety. "
        "visual_signature must be a short factual phrase describing visible evidence."
    )

    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {
            "type": "text",
            "text": f"Reporter description: {description or 'No description provided.'}",
        },
    ]

    if image_bytes:
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        mime = image_mime_type or "image/jpeg"
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            }
        )
    elif image_url:
        content.append({"type": "image_url", "image_url": {"url": image_url}})

    response_text = _chat_completion([{"role": "user", "content": content}])
    parsed = _extract_json(response_text)

    required_keys = {"issue_type", "severity", "department", "summary", "visual_signature"}
    if not required_keys.issubset(parsed.keys()):
        raise AIIntegrationError("AI analysis response missing required keys.")

    return {
        "issue_type": str(parsed["issue_type"]).strip(),
        "severity": str(parsed["severity"]).strip().lower(),
        "department": str(parsed["department"]).strip(),
        "summary": str(parsed["summary"]).strip(),
        "visual_signature": str(parsed["visual_signature"]).strip(),
    }


def create_text_embedding(text: str) -> list[float]:
    settings = get_settings()
    if not settings.openai_api_key:
        raise AIIntegrationError("OPENAI_API_KEY is not configured.")

    url = f"{settings.openai_base_url}/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": settings.openai_embedding_model, "input": text}

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=45.0)
    except httpx.HTTPError as exc:
        raise AIIntegrationError(f"Embedding request failed: {exc}") from exc

    if response.status_code >= 400:
        raise AIIntegrationError(
            f"Embedding request failed with status {response.status_code}: {response.text[:300]}"
        )

    data = response.json()
    try:
        return data["data"][0]["embedding"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AIIntegrationError("Unexpected AI response format for embedding.") from exc
