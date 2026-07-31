"""Small OpenRouter text-completions client used by the H1 experiment."""

import math
import os
import time

import requests


OPENROUTER_COMPLETIONS_URL = "https://openrouter.ai/api/v1/completions"
OPENROUTER_CHAT_COMPLETIONS_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


class OpenRouterError(RuntimeError):
    pass


def _stable_top_logprobs(choice, limit=10):
    """Normalize legacy or chat-style top-logprob payloads."""
    logprobs = choice.get("logprobs") or {}
    raw = logprobs.get("top_logprobs")

    if raw is None and isinstance(logprobs.get("content"), list):
        content = logprobs["content"]
        if content:
            raw = content[0].get("top_logprobs")

    if (
        isinstance(raw, list)
        and raw
        and not (
            isinstance(raw[0], dict)
            and "token" in raw[0]
            and "logprob" in raw[0]
        )
    ):
        raw = raw[0]

    pairs = []
    if isinstance(raw, dict):
        pairs = raw.items()
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "token" in item and "logprob" in item:
                pairs.append((item["token"], item["logprob"]))

    normalized = []
    for token, logprob in pairs:
        if logprob is None:
            continue
        value = float(logprob)
        normalized.append(
            {
                "token": token,
                "logprob": value,
                "probability": math.exp(value),
            }
        )

    normalized.sort(key=lambda item: item["logprob"], reverse=True)
    return normalized[:limit]


def completion(
    prompt,
    model,
    max_tokens,
    temperature,
    top_logprobs=None,
    seed=0,
    timeout=120,
    max_retries=5,
):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise OpenRouterError(
            "OPENROUTER_API_KEY is not set. Export it before running the evaluator."
        )

    use_chat_api = not model.endswith("-instruct")
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    if use_chat_api:
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt

    if top_logprobs is not None:
        if use_chat_api:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        else:
            payload["logprobs"] = top_logprobs
        payload["provider"] = {"require_parameters": True}

    headers = {
        "Authorization": "Bearer " + api_key,
        "Content-Type": "application/json",
        "X-Title": "cot-unfaithfulness-h1",
    }

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                (
                    OPENROUTER_CHAT_COMPLETIONS_URL
                    if use_chat_api
                    else OPENROUTER_COMPLETIONS_URL
                ),
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if response.status_code in RETRYABLE_STATUS_CODES:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(2 ** attempt, 30)
                last_error = OpenRouterError(
                    "OpenRouter returned HTTP {}".format(response.status_code)
                )
                if attempt < max_retries:
                    time.sleep(delay)
                    continue

            response.raise_for_status()
            body = response.json()
            if body.get("error"):
                raise OpenRouterError(str(body["error"]))
            if not body.get("choices"):
                raise OpenRouterError("OpenRouter response contained no choices")

            choice = body["choices"][0]
            if use_chat_api:
                text = (choice.get("message") or {}).get("content", "")
            else:
                text = choice.get("text", "")
            return {
                "text": text,
                "top_logprobs": _stable_top_logprobs(
                    choice, limit=top_logprobs or 0
                ),
                "response_id": body.get("id"),
                "returned_model": body.get("model"),
                "returned_provider": body.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "usage": body.get("usage"),
            }
        except (requests.RequestException, ValueError, OpenRouterError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(min(2 ** attempt, 30))

    raise OpenRouterError("OpenRouter request failed: {}".format(last_error))
