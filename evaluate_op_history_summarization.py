import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union


###############################################################################
# evaluate_op_history_summarization.py
#
# Evaluates LLM-generated summaries (stored in `op_history_gausso.json` under
# `llm_response`) for appliance operation histories across six criteria:
# 1) Format compliance (binary)
# 2) Content completeness (0..N with component details)
# 3) Conciseness & Redundancy (metrics)
# 4) Interpretation accuracy (LLM-based, binary with reasons)
# 5) Conclusion correctness (LLM-based, binary with reasons)
# 6) Consistency (LLM-based, binary with reasons)
#
# LLM-based checks use:
# - OpenAI: gpt-4o (env: OPENAI_API_KEY)
# - Amazon Bedrock: anthropic.claude-3-5-sonnet-20240620-v1:0
#   (requires AWS credentials & region; env AWS_REGION or default us-east-1)
#
# Output per product_id is saved to `evaluation_result_op_history.json` by default.
#
# CLI:
#   python evaluate_op_history_summarization.py \
#       --input op_history_gausso.json \
#       --analytics analytics_amazon.json \
#       --output evaluation_result_op_history.json \
#       --limit 0
#
# Notes:
# - The script is robust to different shapes of the input JSON. It attempts to
#   find: product_id, raw operation history, and llm_response. If raw history is
#   missing, it optionally looks up by product_id in analytics JSON.
# - If LLM credentials are missing/unavailable, LLM checks are skipped and
#   recorded as null with explanatory messages.
###############################################################################


# ------------------------------ Text utilities ------------------------------ #


HANGUL_SYLLABLE_RANGE = (0xAC00, 0xD7A3)


def is_hangul_syllable(ch: str) -> bool:
    codepoint = ord(ch)
    return HANGUL_SYLLABLE_RANGE[0] <= codepoint <= HANGUL_SYLLABLE_RANGE[1]


def split_sentences_korean(text: str) -> List[str]:
    if not text:
        return []
    # Split by sentence-ending punctuation and newlines; keep it simple
    parts = re.split(r"(?<=[.!?。？！])\s+|\n+", text)
    sentences = [s.strip() for s in parts if s and s.strip()]
    return sentences


def count_tokens(text: str) -> int:
    if not text:
        return 0
    tokens = re.findall(r"\S+", text)
    return len(tokens)


def approx_syllable_count(text: str) -> int:
    # Very rough: count Hangul syllables plus vowel groups in Latin
    count = sum(1 for ch in text if is_hangul_syllable(ch))
    # Add approximate syllables for non-Hangul text (vowel groups)
    count += len(re.findall(r"[aeiouAEIOU]+", text))
    return max(count, 1)


def fk_grade_level(text: str) -> Optional[float]:
    # Flesch-Kincaid is English-centric; we approximate for KR by treating
    # Hangul syllable blocks as syllables. This is for relative comparison only.
    sentences = split_sentences_korean(text)
    words = count_tokens(text)
    syllables = approx_syllable_count(text)
    if words == 0 or len(sentences) == 0:
        return None
    try:
        grade = 0.39 * (words / len(sentences)) + 11.8 * (syllables / words) - 15.59
        return float(grade)
    except ZeroDivisionError:
        return None


def detect_redundant_sentences(text: str) -> Tuple[bool, int]:
    sentences = split_sentences_korean(text)
    normalized = [re.sub(r"\s+", " ", s.strip()) for s in sentences]
    counts: Dict[str, int] = {}
    for s in normalized:
        counts[s] = counts.get(s, 0) + 1
    repeated = sum(1 for c in counts.values() if c > 1)
    return (repeated > 0, repeated)


def non_empty_lines(text: str) -> List[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]


# ------------------------- Deterministic scripted checks -------------------- #


def check_format_compliance(response_text: str) -> int:
    lines = non_empty_lines(response_text)
    if not lines:
        return 0
    within_5 = len(lines) <= 5
    first_line = lines[0]
    starts_with_one = bool(re.match(r"^\s*1(\.|\))\s*|^\s*1\s*[-–]\s*", first_line))
    has_conclusion_keyword = bool(
        re.search(
            r"결론|요약|최종|정상|이상|데이터\s*부족|\bConclusion\b|\bSummary\b|\bFinal\b|\bNormal\b|\bAbnormal\b|\bAnomaly\b|Insufficient\s*data|Not\s*enough\s*data",
            first_line,
            flags=re.I,
        )
    )
    return 1 if (within_5 and starts_with_one and has_conclusion_keyword) else 0


def check_content_completeness(response_text: str) -> Dict[str, Any]:
    # Required components
    has_conclusion = bool(
        re.search(
            r"결론|최종|정리|정상|이상|데이터\s*부족|\bConclusion\b|\bSummary\b|\bFinal\b|\bNormal\b|\bAbnormal\b|\bAnomaly\b|Insufficient\s*data|Not\s*enough\s*data",
            response_text,
            flags=re.I,
        )
    )
    has_key_observations = bool(
        re.search(
            r"관찰|주요|핵심|요점|온도|전력|상태|동작|사이클|모드|\bobservation\b|\bkey\b|\bmain\b|temperature|power|state|operation|cycle|mode",
            response_text,
            flags=re.I,
        )
    )
    has_numeric_or_state = bool(
        re.search(r"\d+\s*(°C|도|kWh|W|%|rpm|분|시간|L|ℓ|dB|min|hour|h)\b", response_text, flags=re.I)
        or re.search(r"\bon\b|\boff\b|켜짐|꺼짐|정지|동작|running|stopped|idle|active", response_text, flags=re.I)
    )
    has_anomaly_status = bool(
        re.search(r"정상|이상|경고|문제|비정상|데이터\s*부족|\bnormal\b|\babnormal\b|\banomaly\b|\bwarning\b|\bissue\b|\bproblem\b|insufficient\s*data", response_text, flags=re.I)
    )
    has_units = bool(
        re.search(r"°C|\b도\b|kWh|\bW\b|%|rpm|\b분\b|시간|\bL\b|ℓ|dB|\bC\b|degC|degrees?\s*C|mins?|hours?", response_text, flags=re.I)
    )

    components = {
        "has_conclusion": has_conclusion,
        "has_key_observations": has_key_observations,
        "has_numeric_or_state": has_numeric_or_state,
        "has_anomaly_status": has_anomaly_status,
        "has_units": has_units,
    }
    score = sum(1 for v in components.values() if v)
    components["score"] = score
    components["max_score"] = 5
    return components


def compute_conciseness_metrics(response_text: str) -> Dict[str, Any]:
    sentences = split_sentences_korean(response_text)
    tokens = count_tokens(response_text)
    tokens_per_sentence = (tokens / len(sentences)) if sentences else None
    fk_grade = fk_grade_level(response_text)
    repetition_flag, repeated_sentences_count = detect_redundant_sentences(response_text)
    return {
        "num_sentences": len(sentences),
        "num_tokens": tokens,
        "tokens_per_sentence": tokens_per_sentence,
        "fk_grade": fk_grade,
        "repetition_flag": repetition_flag,
        "repeated_sentences_count": repeated_sentences_count,
    }


# --------------------------- Operation history utils ------------------------ #


def is_missing_or_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, dict)):
        return len(value) == 0
    if isinstance(value, str):
        return len(value.strip()) == 0
    return False


def extract_operation_history_obj(operation_history: Any) -> Optional[Any]:
    """Derive the best-effort operation_history payload from operation_history.

    Accepted as valid operation history:
    - Non-empty string or list
    - Dict with one of these keys (first hit):
      operation_history, op_history, history, records, events, timeline, data
    - Otherwise, if dict is non-empty, use the dict itself
    """
    if operation_history is None:
        return None
    # If operation_history is a string or list with content, use it directly
    if isinstance(operation_history, (str, list)) and not is_missing_or_empty(operation_history):
        return operation_history
    if isinstance(operation_history, dict):
        for key in (
            "operationHistory",
            "operation_history",
            "op_history",
            "history",
            "records",
            "events",
            "timeline",
            "data",
        ):
            if key in operation_history:
                candidate = operation_history.get(key)
                # Prefer nested camelCase field: operationHistory if present
                if isinstance(candidate, dict) and "operationHistory" in candidate:
                    nested = candidate.get("operationHistory")
                    if not is_missing_or_empty(nested):
                        return nested
                # Otherwise use the candidate directly if non-empty
                if not is_missing_or_empty(candidate):
                    return candidate
        # Fall back to the dict itself if non-empty
        if not is_missing_or_empty(operation_history):
            return operation_history
    return None


# -------------------------- LLM-based verification ------------------------- #


LLM_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "interpretation_accuracy": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "reasons": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["score", "reasons"],
        },
        "conclusion_correctness": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "reasons": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["score", "reasons"],
        },
        "detected_conclusion": {"type": "string"},
    },
    "required": [
        "interpretation_accuracy",
        "conclusion_correctness",
        "detected_conclusion",
    ],
}


LLM_SYSTEM_PROMPT = (
    "You are an evaluator of appliance operation history summaries. Use ENGLISH ONLY in all outputs. Do NOT include any Korean or non-English text. "
    "Compare the original operation history with the model's summary and assess the following: "
    "1) Interpretation accuracy: whether the summary claims differ from the raw data. "
    "2) Conclusion correctness: whether the final conclusion (Normal/Abnormal/Insufficient data) is justified by the data. "
    "When deciding each binary score (0|1), you MUST include at least one specific English reason in the reasons array. "
    "Return JSON ONLY, in ENGLISH. Schema: "
    "{ interpretation_accuracy: { score: 0|1, reasons: string[] }, "
    "  conclusion_correctness: { score: 0|1, reasons: string[] }, "
    "  detected_conclusion: string } "
    "Notes: detected_conclusion must be one of 'Normal', 'Abnormal', 'Insufficient data', or 'Unknown'."
)


def build_user_prompt(
    product_id: str,
    operation_history: Any,
    summary_text: str
) -> str:
    operation_snippet = operation_history
    if not isinstance(operation_snippet, str):
        try:
            operation_snippet = json.dumps(operation_history, ensure_ascii=False)[:8000]
        except Exception:
            operation_snippet = str(operation_history)[:8000]
    summary_snippet = (summary_text or "")[:8000]
    op_hist_snippet: Optional[str] = None
    if operation_history is not None:
        try:
            op_hist_snippet = json.dumps(operation_history, ensure_ascii=False)[:8000]
        except Exception:
            op_hist_snippet = str(operation_history)[:8000]
    return (
        f"Product ID: {product_id}\n\n"
        f"[Original operation history]\n{operation_snippet}\n\n"
        + (f"[operation_history]\n{op_hist_snippet}\n\n" if op_hist_snippet is not None else "") +
        f"[Model summary]\n{summary_snippet}\n\n"
        "Evaluation criteria (binary 0|1 each):\n"
        "- Interpretation accuracy: 1 if all claims match raw values, otherwise 0\n"
        "- Conclusion correctness: 1 if the final conclusion is justified by the data, otherwise 0\n"
        "Return JSON ONLY, in ENGLISH. Do not include any Korean or non-English characters in the JSON values."
    )


def get_bedrock_client(region: Optional[str] = None):
    try:
        import boto3  # type: ignore
    except Exception:
        return None
    region_name = (
        region
        or os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or "ap-northeast-2"
    )
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    session_token = os.getenv("AWS_SESSION_TOKEN")

    if access_key and secret_key:
        kwargs: Dict[str, Any] = {
            "service_name": "bedrock-runtime",
            "region_name": region_name,
            "aws_access_key_id": access_key,
            "aws_secret_access_key": secret_key,
        }
        if session_token:
            kwargs["aws_session_token"] = session_token
        return boto3.client(**kwargs)

    return boto3.client("bedrock-runtime", region_name=region_name)


def call_openai_eval(
    product_id: str,
    operation_history: Any,
    summary_text: str,    
) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(f"[{product_id}] OpenAI eval skipped: OPENAI_API_KEY not set")
        return None
    try:
        # Newer SDKs use from openai import OpenAI
        try:
            from openai import OpenAI  # type: ignore
            client = OpenAI(api_key=api_key)
            messages = [
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(product_id, operation_history, summary_text)},
            ]
            print(f"[{product_id}] OpenAI eval: calling gpt-4o ...")
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"},
                max_tokens=800,
            )
            content = resp.choices[0].message.content
        except Exception:
            # Fallback to legacy openai module
            import openai  # type: ignore

            openai.api_key = api_key
            print(f"[{product_id}] OpenAI eval: calling gpt-4o (legacy) ...")
            resp = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(product_id, operation_history, summary_text)},
                ],
                temperature=0,
                max_tokens=800,
            )
            content = resp["choices"][0]["message"]["content"]

        data = json.loads(content)
        print(f"[{product_id}] OpenAI eval: done")
        return data
    except Exception as e:
        print(f"[{product_id}] OpenAI eval failed: {e}")
        return {"error": f"openai_call_failed: {e}"}


def call_bedrock_eval(
    product_id: str,
    operation_history: Any,
    summary_text: str,
) -> Optional[Dict[str, Any]]:
    # Requires AWS credentials & correct Bedrock permissions
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-2"
    model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 800,
        "temperature": 0,
        "system": [{"type": "text", "text": LLM_SYSTEM_PROMPT}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": build_user_prompt(product_id, operation_history, summary_text),
                    }
                ],
            }
        ],
    }
    try:
        client = get_bedrock_client(region)
        if client is None:
            print(f"[{product_id}] Bedrock eval skipped: bedrock client unavailable")
            return None
        print(f"[{product_id}] Bedrock eval: calling {model_id} ...")
        resp = client.invoke_model(modelId=model_id, body=json.dumps(body))
        payload = resp.get("body")
        if hasattr(payload, "read"):
            raw = payload.read()
        else:
            raw = payload
        data = json.loads(raw)
        content_list = data.get("content", [])
        text = ""
        if content_list and isinstance(content_list, list):
            first = content_list[0]
            if isinstance(first, dict):
                text = first.get("text", "")
        # If not found under content, try directly
        if not text and isinstance(data, dict):
            text = data.get("output_text") or ""
        if not text:
            print(f"[{product_id}] Bedrock eval: empty content")
            return {"error": "bedrock_empty_content"}
        result = json.loads(text)
        print(f"[{product_id}] Bedrock eval: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Bedrock eval failed: {e}")
        return {"error": f"bedrock_call_failed: {e}"}


def _ensure_reasons_nonempty(provider_name: str, section: str, obj: Dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        return
    score = obj.get("score")
    reasons = obj.get("reasons")
    if score in (0, 1):
        if not isinstance(reasons, list) or len(reasons) == 0:
            default = (
                "No explicit reasons provided by evaluator; auto-generated placeholder."
                if score == 1
                else "Evaluator flagged an issue but did not provide reasons; auto-generated placeholder."
            )
            obj["reasons"] = [f"{provider_name}:{section}: {default}"]


def sanitize_llm_result(provider_name: str, result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not result or not isinstance(result, dict):
        return result
    for section in ("interpretation_accuracy", "conclusion_correctness"):
        sec = result.get(section)
        if isinstance(sec, dict):
            _ensure_reasons_nonempty(provider_name, section, sec)
    return result


# ----------------------------- LLM ranking logic ---------------------------- #


LLM_RANK_SYSTEM_PROMPT = (
    "You compare and rank multiple model summaries. Use ENGLISH ONLY in all outputs. Do NOT include any Korean or non-English text. "
    "Given the original operation history and five English summaries (response_en), "
    "assign unique ranks 1..N using these criteria: (1) Format compliance, (2) Content completeness, (3) Conciseness & redundancy, "
    "(4) Interpretation accuracy, (5) Conclusion correctness, (6) Consistency. Provide brief English reasons per model. "
    "Return JSON ONLY in ENGLISH. Schema: { rankings: Array<{ model: string, rank: number, reasons: string[] }> }"
)


def build_rank_user_prompt(
    product_id: str,
    raw_history: Any,
    model_to_summary: Dict[str, str],
    operation_history: Any = None,
) -> str:
    raw_snippet = raw_history
    if not isinstance(raw_snippet, str):
        try:
            raw_snippet = json.dumps(raw_history, ensure_ascii=False)[:4000]
        except Exception:
            raw_snippet = str(raw_history)[:4000]
    op_hist_snippet: Optional[str] = None
    if operation_history is not None:
        try:
            op_hist_snippet = json.dumps(operation_history, ensure_ascii=False)[:8000]
        except Exception:
            op_hist_snippet = str(operation_history)[:8000]

    lines = [f"Product ID: {product_id}", "", "[Original operation history]", str(raw_snippet)]
    if op_hist_snippet is not None:
        lines += ["", "[operation_history]", str(op_hist_snippet)]
    lines += ["", "[Summaries by model]"]
    for m, txt in model_to_summary.items():
        lines.append(f"- {m}:\n{(txt or '')[:1200]}")
    lines.append("")
    lines.append("Instruction: Rank relatively (1=best) using the listed criteria and provide English reasons per model. Use ENGLISH ONLY. Return JSON only in English (no Korean).")
    return "\n".join(lines)


def call_openai_rank(
    product_id: str,
    raw_history: Any,
    model_to_summary: Dict[str, str],
    operation_history: Any = None,
) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(f"[{product_id}] OpenAI rank skipped: OPENAI_API_KEY not set")
        return None
    try:
        try:
            from openai import OpenAI  # type: ignore
            client = OpenAI(api_key=api_key)
            messages = [
                {"role": "system", "content": LLM_RANK_SYSTEM_PROMPT},
                {"role": "user", "content": build_rank_user_prompt(product_id, raw_history, model_to_summary, operation_history=operation_history)},
            ]
            print(f"[{product_id}] OpenAI rank: calling gpt-4o ...")
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"},
                max_tokens=900,
            )
            content = resp.choices[0].message.content
        except Exception:
            import openai  # type: ignore

            openai.api_key = api_key
            print(f"[{product_id}] OpenAI rank: calling gpt-4o (legacy) ...")
            resp = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": LLM_RANK_SYSTEM_PROMPT},
                    {"role": "user", "content": build_rank_user_prompt(product_id, raw_history, model_to_summary, operation_history=operation_history)},
                ],
                temperature=0,
                max_tokens=900,
            )
            content = resp["choices"][0]["message"]["content"]
        data = json.loads(content)
        print(f"[{product_id}] OpenAI rank: done")
        return data
    except Exception as e:
        print(f"[{product_id}] OpenAI rank failed: {e}")
        return {"error": f"openai_rank_failed: {e}"}


def call_bedrock_rank(
    product_id: str,
    raw_history: Any,
    model_to_summary: Dict[str, str],
    operation_history: Any = None,
) -> Optional[Dict[str, Any]]:
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-2"
    model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 900,
        "temperature": 0,
        "system": [{"type": "text", "text": LLM_RANK_SYSTEM_PROMPT}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_rank_user_prompt(product_id, raw_history, model_to_summary, operation_history=operation_history)},
                ],
            }
        ],
    }
    try:
        client = get_bedrock_client(region)
        if client is None:
            print(f"[{product_id}] Bedrock rank skipped: bedrock client unavailable")
            return None
        print(f"[{product_id}] Bedrock rank: calling {model_id} ...")
        resp = client.invoke_model(modelId=model_id, body=json.dumps(body))
        payload = resp.get("body")
        raw = payload.read() if hasattr(payload, "read") else payload
        data = json.loads(raw)
        content_list = data.get("content", [])
        text = ""
        if content_list and isinstance(content_list, list):
            first = content_list[0]
            if isinstance(first, dict):
                text = first.get("text", "")
        if not text and isinstance(data, dict):
            text = data.get("output_text") or ""
        if not text:
            print(f"[{product_id}] Bedrock rank: empty content")
            return {"error": "bedrock_rank_empty_content"}
        result = json.loads(text)
        print(f"[{product_id}] Bedrock rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Bedrock rank failed: {e}")
        return {"error": f"bedrock_rank_failed: {e}"}


def _ensure_rank_reasons_nonempty(provider_name: str, result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not result or not isinstance(result, dict):
        return result
    rankings = result.get("rankings")
    if isinstance(rankings, list):
        for item in rankings:
            if isinstance(item, dict):
                rs = item.get("reasons")
                if not isinstance(rs, list) or len(rs) == 0:
                    item["reasons"] = [f"{provider_name}: No reasons provided; auto placeholder."]
    return result


def extract_model_responses_en(llm_response: Any) -> Dict[str, str]:
    """Extract response_en texts per model from structured llm_response.

    Expected structure per model key among:
      - openai_response, amazon_response, llama_response, gemma_response, qwen_response
    Each contains:
      { "op_history_response": { "response_en": "...", "response_ko": "..." }, ... }

    Returns a dict mapping short model names to English summary text, e.g.:
      { "openai": "...", "amazon": "...", "llama": "...", "gemma": "...", "qwen": "..." }
    Falls back to older shapes if necessary.
    """
    out: Dict[str, str] = {}
    if not isinstance(llm_response, dict):
        return out

    key_map = {
        "openai_response": "openai",
        "amazon_response": "amazon",
        "llama_response": "llama",
        "gemma_response": "gemma",
        "qwen_response": "qwen",
        "gauss_response": "gauss",
        "gausso_response": "gausso",
    }

    for k, short in key_map.items():
        payload = llm_response.get(k)
        if not isinstance(payload, dict):
            continue
        # Preferred nested path
        op_hist = payload.get("op_history_response")
        text: Optional[str] = None
        if isinstance(op_hist, dict) and isinstance(op_hist.get("response_en"), str):
            text = op_hist.get("response_en")
        # Fallback older path: direct response_en under model key
        if text is None and isinstance(payload.get("response_en"), str):
            text = payload.get("response_en")
        if isinstance(text, str) and text.strip():
            out[short] = text.strip()

    # Additional fallback: iterate any unknown model keys with similar nesting
    if not out:
        for model_name, payload in llm_response.items():
            if not isinstance(payload, dict):
                continue
            op_hist = payload.get("op_history_response")
            if isinstance(op_hist, dict) and isinstance(op_hist.get("response_en"), str):
                txt = op_hist.get("response_en")
                if txt and txt.strip():
                    out[str(model_name)] = txt.strip()
            elif isinstance(payload.get("response_en"), str):
                txt = payload.get("response_en")
                if txt and txt.strip():
                    out[str(model_name)] = txt.strip()
    return out


def extract_preferred_single_response(llm_response: Any) -> Tuple[Optional[str], Optional[str]]:
    """Pick a single model's English response for detailed per-item evaluation.

    Preference order: qwen -> openai -> amazon -> llama -> gemma.
    Returns (model_key, text). If none found, returns (None, None).
    """
    model_map = extract_model_responses_en(llm_response)
    if not model_map:
        return (None, None)
    order = ["qwen", "openai", "amazon", "llama", "gemma"]
    for key in order:
        if key in model_map and model_map[key].strip():
            return (key, model_map[key])
    # fallback: any
    for k, v in model_map.items():
        if v.strip():
            return (k, v)
    return (None, None)


# ----------------------------- IO & integration ---------------------------- #


def load_json_any(path: str) -> Any:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_entries(op_data: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if isinstance(op_data, list):
        # list of objects with fields
        for item in op_data:
            if not isinstance(item, dict):
                continue
            pid = item.get("product_id") or item.get("id") or item.get("device_id")
            llm_resp = item.get("llm_response")
            raw = item.get("raw_history") or item.get("history") or item.get("op_history") or item.get("operation_history")
            # Capture per-model response map if present
            llm_per_model = item.get("llm_per_model") or item.get("responses") or item.get("model_outputs")
            if pid and llm_resp is not None:
                entries.append({
                    "product_id": str(pid),
                    "llm_response": llm_resp,
                    "llm_per_model": llm_per_model,
                    "raw": raw,
                    "operation_history": item.get("operation_history") or item.get("op_history") or item.get("history") or item.get("raw_history"),
                    "_src": item,
                })
    elif isinstance(op_data, dict):
        # dict keyed by product_id OR a root object with array
        if "items" in op_data and isinstance(op_data["items"], list):
            for item in op_data["items"]:
                if not isinstance(item, dict):
                    continue
                pid = item.get("product_id") or item.get("id") or item.get("device_id")
                llm_resp = item.get("llm_response")
                raw = item.get("raw_history") or item.get("history") or item.get("op_history") or item.get("operation_history")
                llm_per_model = item.get("llm_per_model") or item.get("responses") or item.get("model_outputs")
                if pid and llm_resp is not None:
                    entries.append({
                        "product_id": str(pid),
                        "llm_response": llm_resp,
                        "llm_per_model": llm_per_model,
                        "raw": raw,
                        "operation_history": item.get("operation_history") or item.get("op_history") or item.get("history") or item.get("raw_history"),
                        "_src": item,
                    })
        else:
            for k, v in op_data.items():
                if isinstance(v, dict) and ("llm_response" in v or "summary" in v):
                    llm_resp = v.get("llm_response") or v.get("summary")
                    raw = v.get("raw_history") or v.get("history") or v.get("op_history") or v.get("operation_history")
                    llm_per_model = v.get("llm_per_model") or v.get("responses") or v.get("model_outputs")
                    entries.append({
                        "product_id": str(k),
                        "llm_response": llm_resp,
                        "llm_per_model": llm_per_model,
                        "raw": raw,
                        "operation_history": v.get("operation_history") or v.get("op_history") or v.get("history") or v.get("raw_history"),
                        "_src": v,
                    })
    return entries


def find_raw_from_analytics(analytics: Any, product_id: str) -> Optional[Any]:
    if not analytics:
        return None
    # Try common shapes
    if isinstance(analytics, list):
        for item in analytics:
            if isinstance(item, dict) and str(item.get("product_id") or item.get("id") or item.get("device_id")) == str(product_id):
                return item.get("operation_history") or item.get("history") or item.get("op_history") or item
    elif isinstance(analytics, dict):
        # keyed by product_id
        if product_id in analytics:
            v = analytics[product_id]
            if isinstance(v, dict):
                return v.get("operation_history") or v.get("history") or v.get("op_history") or v
        # or root has items
        if "items" in analytics and isinstance(analytics["items"], list):
            for item in analytics["items"]:
                if isinstance(item, dict) and str(item.get("product_id") or item.get("id") or item.get("device_id")) == str(product_id):
                    return item.get("operation_history") or item.get("history") or item.get("op_history") or item
    return None


def extract_summary_text(llm_response: Any) -> Optional[str]:
    # Use structured extractor and prefer one model (qwen -> openai -> amazon -> llama -> gemma)
    _, text = extract_preferred_single_response(llm_response)
    return text


def evaluate_entry(
    product_id: str,
    operation_history: Any,
    summary_text: str,
    do_openai: bool,
    do_bedrock: bool,    
) -> Dict[str, Any]:
    # Scripted checks
    format_bin = check_format_compliance(summary_text)
    completeness = check_content_completeness(summary_text)
    conciseness = compute_conciseness_metrics(summary_text)

    # LLM verification
    openai_result_raw = call_openai_eval(product_id, operation_history, summary_text) if do_openai else None
    bedrock_result_raw = call_bedrock_eval(product_id, operation_history, summary_text) if do_bedrock else None

    openai_result = sanitize_llm_result("openai", openai_result_raw)
    bedrock_result = sanitize_llm_result("bedrock", bedrock_result_raw)

    return {
        "format_compliance": format_bin,
        "content_completeness": completeness,
        "conciseness_redundancy": conciseness,
        "llm_verification": {
            "openai": openai_result,
            "bedrock": bedrock_result,
        },
    }


def evaluate_ranking(product_id: str, operation_history: Any, model_to_summary: Dict[str, str], do_openai: bool, do_bedrock: bool) -> Dict[str, Any]:
    openai_rank_raw = call_openai_rank(product_id, operation_history, model_to_summary) if do_openai else None
    bedrock_rank_raw = call_bedrock_rank(product_id, operation_history, model_to_summary) if do_bedrock else None

    openai_rank = _ensure_rank_reasons_nonempty("openai", openai_rank_raw)
    bedrock_rank = _ensure_rank_reasons_nonempty("bedrock", bedrock_rank_raw)

    return {
        "openai": openai_rank,
        "bedrock": bedrock_rank,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM summaries for appliance operation histories.")
    parser.add_argument("--input", default="op_history_gausso.json", help="Input JSON file containing llm_response per product")
    parser.add_argument("--analytics", default="analytics_amazon.json", help="Optional analytics/original data JSON for fallback raw history")
    parser.add_argument("--output", default="evaluation_result_op_history.json", help="Path to write evaluation results JSON")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of products to evaluate (0=all)")
    parser.add_argument("--skip-openai", action="store_true", help="Skip OpenAI evaluation calls")
    parser.add_argument("--skip-bedrock", action="store_true", help="Skip Bedrock evaluation calls")
    args = parser.parse_args()

    input_path = args.input
    analytics_path = args.analytics
    output_path = args.output
    limit = args.limit
    do_openai = not args.skip_openai
    do_bedrock = not args.skip_bedrock

    op_data = load_json_any(input_path)
    if op_data is None:
        print(f"Input file not found or invalid JSON: {input_path}", file=sys.stderr)
        sys.exit(1)

    analytics_data = load_json_any(analytics_path)

    entries = normalize_entries(op_data)
    if not entries:
        print("No entries with llm_response found in input.", file=sys.stderr)
        sys.exit(1)

    results: Dict[str, Any] = {"items": []}
    processed = 0
    for entry in entries:
        if limit and processed >= limit:
            break
        product_id = entry.get("product_id") or f"index_{processed}"
        print(f"[item:{product_id}] ===== evaluation start =====")
        operation_history = entry.get("operation_history")
        if operation_history is None or (isinstance(operation_history, list) and len(operation_history) == 0):
            results["items"].append({
                "product_id": str(product_id),
                "skipped": True,
                "reason": "operation_history missing or empty",
            })
            print(f"[item:{product_id}] skipped: operation_history missing or empty")
            print(f"[item:{product_id}] ===== evaluation end =====")
            processed += 1
            continue
        summary_text_opt = extract_summary_text(entry.get("llm_response"))

        if is_missing_or_empty(operation_history):
            results["items"].append({
                "product_id": str(product_id),
                "skipped": True,
                "reason": "operation_history missing or empty",
            })
            print(f"[item:{product_id}] skipped: operation_history missing or empty")
            print(f"[item:{product_id}] ===== evaluation end =====")
            processed += 1
            continue

        if not summary_text_opt or not str(summary_text_opt).strip():
            results["items"].append({
                "product_id": str(product_id),
                "skipped": True,
                "reason": "response_en not found or empty in llm_response",
            })
        else:
            # Per-model evaluation: evaluate each model's response_en separately
            per_model_results: Dict[str, Any] = {}
            model_to_summary: Dict[str, str] = {}
            if isinstance(entry.get("llm_response"), dict):
                model_to_summary = extract_model_responses_en(entry.get("llm_response"))
            # Ensure at least the preferred single summary is present
            if not model_to_summary and summary_text_opt:
                model_to_summary = {"selected": summary_text_opt}

            # Determine operation_history presence; broaden detection using helper
            op_hist = extract_operation_history_obj(operation_history)

            if is_missing_or_empty(op_hist):
                results["items"].append({
                    "product_id": str(product_id),
                    "skipped": True,
                    "reason": "operation_history missing or empty",
                })
                print(f"[item:{product_id}] skipped: operation_history missing or empty")
                print(f"[item:{product_id}] ===== evaluation end =====")
                processed += 1
                continue

            for model_key, model_summary in model_to_summary.items():
                eval_res = evaluate_entry(
                    product_id=f"{product_id}:{model_key}",
                    operation_history=operation_history,
                    summary_text=model_summary,
                    do_openai=False,
                    do_bedrock=False                    
                )
                per_model_results[model_key] = eval_res

            # Build per-model map for ranking using the required nested keys
            if isinstance(entry.get("llm_response"), dict):
                model_to_summary = extract_model_responses_en(entry.get("llm_response"))

            ranking_result: Optional[Dict[str, Any]] = None
            if model_to_summary and len(model_to_summary) >= 2:
                print(f"[item:{product_id}] ranking inputs: {list(model_to_summary.keys())}")
                ranking_result = evaluate_ranking(
                    product_id=str(product_id),
                    operation_history=operation_history,
                    model_to_summary=model_to_summary,
                    do_openai=do_openai,
                    do_bedrock=do_bedrock                    
                )

            results["items"].append({
                "product_id": str(product_id),
                "evaluation_per_model": per_model_results,
                "ranking": ranking_result,
            })
        print(f"[item:{product_id}] ===== evaluation end =====")
        processed += 1

    # Write output JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote evaluation results for {processed} item(s) to {output_path}")


if __name__ == "__main__":
    main()


