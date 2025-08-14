import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple


# ------------------------------- IO utilities ------------------------------- #


def load_json_any(path: str) -> Any:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------- Analytics/diagnosis list extraction ----------------- #


def extract_diagnosis_entries(analytics_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten analytics.analytics.diagnosisLists[*].diagnosisList[*].

    Returns list of dicts with fields: deviceSubType, code, label, result, description, title.
    """
    entries: List[Dict[str, Any]] = []
    analytics = analytics_obj.get("analytics") if isinstance(analytics_obj, dict) else None
    if not isinstance(analytics, dict):
        return entries
    diag_lists = analytics.get("diagnosisLists")
    if not isinstance(diag_lists, list):
        return entries
    for block in diag_lists:
        if not isinstance(block, dict):
            continue
        device_sub_type = block.get("deviceSubType")
        diagnosis_list = block.get("diagnosisList")
        if not isinstance(diagnosis_list, list):
            continue
        for item in diagnosis_list:
            if not isinstance(item, dict):
                continue
            entries.append(
                {
                    "deviceSubType": device_sub_type,
                    "title": item.get("title"),
                    "label": item.get("diagnosisLabel"),
                    "code": item.get("diagnosisCode"),
                    "result": item.get("diagnosisResult"),
                    "description": item.get("diagnosisDescription"),
                }
            )
    return entries


def summarize_diagnosis_reference(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a compact reference payload for the evaluator."""
    critical_flags: List[str] = []
    summary_items: List[Dict[str, Any]] = []
    for e in entries:
        result = (e.get("result") or "").strip()
        code = e.get("code")
        if result in ("Explain", "Lack") and code:
            critical_flags.append(str(code))
        summary_items.append(
            {
                "code": code,
                "label": e.get("label"),
                "result": result,
                "description": e.get("description"),
            }
        )
    return {
        "total_items": len(entries),
        "items": summary_items,
        "critical_codes_explain_or_lack": critical_flags,
    }


# ---------------------------- Model output parsing -------------------------- #


def extract_model_summaries(llm_response: Any) -> Dict[str, str]:
    """Return map of 8 model keys to their analytics_response.response_en texts.

    Expected keys under llm_response: original_response, openai_response, gemma_response,
    llama_response, qwen_response, amazon_response.
    Each should contain nested: analytics_response.response_en (string).
    """
    out: Dict[str, str] = {}
    if not isinstance(llm_response, dict):
        return out
    key_map = {
        "original_response": "original",
        "openai_response": "openai",
        "gemma_response": "gemma",
        "llama_response": "llama",
        "qwen_response": "qwen",
        "amazon_response": "amazon",
        "gauss_response": "gauss",
        "gausso_response": "gausso",
    }
    for k, short in key_map.items():
        payload = llm_response.get(k)
        if not isinstance(payload, dict):
            continue
        analytics_resp = payload.get("analytics_response")
        text: Optional[str] = None
        if isinstance(analytics_resp, dict) and isinstance(analytics_resp.get("response_en"), str):
            text = analytics_resp.get("response_en")
        elif isinstance(payload.get("response_en"), str):  # fallback
            text = payload.get("response_en")
        if isinstance(text, str) and text.strip():
            out[short] = text.strip()
    return out


# ---------------------------- LLM client utilities -------------------------- #


def get_bedrock_client(region: Optional[str] = None):
    try:
        import boto3  # type: ignore
    except Exception:
        return None
    region_name = (
        region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-2"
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


# -------------------------- LLM ranking for diagnosis ----------------------- #


LLM_RANK_DX_SYSTEM_PROMPT = (
    "You are a professional evaluator of appliance diagnosis summaries. Use ENGLISH ONLY in all outputs. Do NOT include any Korean or non-English text. "
    "Given the reference diagnosis lists and the provided English summaries (response_en), compare and rank them focusing on: "
    "1) Factual Accuracy: compute precision, recall, and F1 for inclusion of core facts (diagnosis codes, results, causes, resolutions) relative to the reference. "
    "Check code-to-meaning mapping, and estimate hallucination rate (proportion of claims not supported by the reference). "
    "2) Coverage: verify presence of required sections (Problem detection, Causes, Remote resolution possibility, Solutions, Potential damages). "
    "Also compute the rate of missing critical issues: any reference items with result 'Explain' or 'Lack' must be acknowledged in the summary. "
    "Assign unique ranks 1..N (1=best), prioritizing Factual Accuracy, then Coverage. Provide concise English reasons per model. "
    "Return JSON ONLY, in ENGLISH. Schema: { rankings: Array<{ model: string, rank: number, reasons: string[] }> }"
)


def build_rank_dx_user_prompt(
    product_id: str,
    device_type: Optional[str],
    reference: Dict[str, Any],
    model_to_summary: Dict[str, str],
) -> str:
    ref_snippet = json.dumps(reference, ensure_ascii=False)[:6000]
    lines: List[str] = [
        f"Item ID: {product_id}",
        f"Device type: {device_type or 'unknown'}",
        "",
        "[Reference diagnosis lists]",
        str(ref_snippet),
        "",
        "[Summaries by model]",
    ]
    for m, txt in model_to_summary.items():
        lines.append(f"- {m}:\n{(txt or '')[:1400]}")
    lines.append("")
    lines.append(
        "Instruction: Rank relatively (1=best) focusing on Factual Accuracy (Precision/Recall/F1, code mapping accuracy, hallucination rate) and Coverage (required sections, missing critical issues). "
        "Provide concise English reasons per model. Use ENGLISH ONLY. Return JSON only."
    )
    return "\n".join(lines)


# ----------------------- Readability-focused ranking ------------------------ #


LLM_RANK_READ_SYSTEM_PROMPT = (
    "You are a writing quality evaluator. Use ENGLISH ONLY in all outputs. Do NOT include any Korean or non-English text. "
    "Given the provided English summaries (response_en), compare and rank them on READABILITY using three dimensions: "
    "1) Conciseness & Redundancy: information density without unnecessary repetition; estimate repetition rate. "
    "2) Language Quality: clarity for non-experts, clean sentence structure, bulleting/sectioning quality, readability (you may estimate FK-score qualitatively). "
    "3) Consistency: conclusion aligns with details; causes logically connect to proposed solutions. "
    "Assign unique ranks 1..N (1=best) based on overall readability. Provide concise English reasons per model referencing these dimensions. "
    "Return JSON ONLY, in ENGLISH. Schema: { rankings: Array<{ model: string, rank: number, reasons: string[] }> }"
)


def build_readability_rank_user_prompt(
    product_id: str,
    model_to_summary: Dict[str, str],
) -> str:
    lines: List[str] = [
        f"Item ID: {product_id}",
        "",
        "[Summaries by model]",
    ]
    for m, txt in model_to_summary.items():
        lines.append(f"- {m}:\n{(txt or '')[:1600]}")
    lines.append("")
    lines.append(
        "Instruction: Rank relatively (1=best) for READABILITY only, considering Conciseness & Redundancy, Language Quality, and Consistency. "
        "Provide concise English reasons per model. Use ENGLISH ONLY. Return JSON only."
    )
    return "\n".join(lines)


def call_openai_rank_readability(
    product_id: str,
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(f"[{product_id}] OpenAI READ rank skipped: OPENAI_API_KEY not set")
        return None
    try:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key)
            messages = [
                {"role": "system", "content": LLM_RANK_READ_SYSTEM_PROMPT},
                {"role": "user", "content": build_readability_rank_user_prompt(product_id, model_to_summary)},
            ]
            print(f"[{product_id}] OpenAI READ rank: calling gpt-4o ...")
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
            print(f"[{product_id}] OpenAI READ rank: calling gpt-4o (legacy) ...")
            resp = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": LLM_RANK_READ_SYSTEM_PROMPT},
                    {"role": "user", "content": build_readability_rank_user_prompt(product_id, model_to_summary)},
                ],
                temperature=0,
                max_tokens=900,
            )
            content = resp["choices"][0]["message"]["content"]
        data = json.loads(content)
        print(f"[{product_id}] OpenAI READ rank: done")
        return data
    except Exception as e:
        print(f"[{product_id}] OpenAI READ rank failed: {e}")
        return {"error": f"openai_read_rank_failed: {e}"}


def call_bedrock_rank_readability(
    product_id: str,
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-2"
    model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 900,
        "temperature": 0,
        "system": [{"type": "text", "text": LLM_RANK_READ_SYSTEM_PROMPT}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_readability_rank_user_prompt(product_id, model_to_summary)},
                ],
            }
        ],
    }
    try:
        client = get_bedrock_client(region)
        if client is None:
            print(f"[{product_id}] Bedrock READ rank skipped: bedrock client unavailable")
            return None
        print(f"[{product_id}] Bedrock READ rank: calling {model_id} ...")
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
            print(f"[{product_id}] Bedrock READ rank: empty content")
            return {"error": "bedrock_read_rank_empty_content"}
        result = json.loads(text)
        print(f"[{product_id}] Bedrock READ rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Bedrock READ rank failed: {e}")
        return {"error": f"bedrock_read_rank_failed: {e}"}

def call_openai_rank_dx(
    product_id: str,
    device_type: Optional[str],
    reference: Dict[str, Any],
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(f"[{product_id}] OpenAI DX rank skipped: OPENAI_API_KEY not set")
        return None
    try:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key)
            messages = [
                {"role": "system", "content": LLM_RANK_DX_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_rank_dx_user_prompt(product_id, device_type, reference, model_to_summary),
                },
            ]
            print(f"[{product_id}] OpenAI DX rank: calling gpt-4o ...")
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"},
                max_tokens=1200,
            )
            content = resp.choices[0].message.content
        except Exception:
            import openai  # type: ignore

            openai.api_key = api_key
            print(f"[{product_id}] OpenAI DX rank: calling gpt-4o (legacy) ...")
            resp = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": LLM_RANK_DX_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_rank_dx_user_prompt(product_id, device_type, reference, model_to_summary),
                    },
                ],
                temperature=0,
                max_tokens=1200,
            )
            content = resp["choices"][0]["message"]["content"]
        data = json.loads(content)
        print(f"[{product_id}] OpenAI DX rank: done")
        return data
    except Exception as e:
        print(f"[{product_id}] OpenAI DX rank failed: {e}")
        return {"error": f"openai_dx_rank_failed: {e}"}


def call_bedrock_rank_dx(
    product_id: str,
    device_type: Optional[str],
    reference: Dict[str, Any],
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-2"
    model_id = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1200,
        "temperature": 0,
        "system": [{"type": "text", "text": LLM_RANK_DX_SYSTEM_PROMPT}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": build_rank_dx_user_prompt(product_id, device_type, reference, model_to_summary),
                    }
                ],
            }
        ],
    }
    try:
        client = get_bedrock_client(region)
        if client is None:
            print(f"[{product_id}] Bedrock DX rank skipped: bedrock client unavailable")
            return None
        print(f"[{product_id}] Bedrock DX rank: calling {model_id} ...")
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
            print(f"[{product_id}] Bedrock DX rank: empty content")
            return {"error": "bedrock_dx_rank_empty_content"}
        result = json.loads(text)
        print(f"[{product_id}] Bedrock DX rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Bedrock DX rank failed: {e}")
        return {"error": f"bedrock_dx_rank_failed: {e}"}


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


# ---------------------------------- Main ------------------------------------ #


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate diagnosis summarization quality across models and rank them per item."
    )
    parser.add_argument(
        "--input",
        default="analytics_gausso.json",
        help="Input analytics JSON with diagnosisLists and llm_response",
    )
    parser.add_argument(
        "--output",
        default="evaluation_result_diagnosis.json",
        help="Path to write ranking results JSON",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of items (0=all)")
    parser.add_argument("--skip-openai", action="store_true", help="Skip OpenAI evaluator")
    parser.add_argument("--skip-bedrock", action="store_true", help="Skip Bedrock evaluator")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output
    limit = args.limit
    do_openai = not args.skip_openai
    do_bedrock = not args.skip_bedrock

    data = load_json_any(input_path)
    if not isinstance(data, list):
        print(f"Input must be a JSON array: {input_path}", file=sys.stderr)
        sys.exit(1)

    results: Dict[str, Any] = {"items": []}
    processed = 0
    for obj in data:
        if limit and processed >= limit:
            break
        if not isinstance(obj, dict):
            continue
        item_id = str(obj.get("product_id") or obj.get("id") or f"index_{processed}")
        analytics = obj.get("analytics") if isinstance(obj, dict) else None
        device_type = None
        if isinstance(analytics, dict):
            device_type = analytics.get("deviceType")

        llm_resp = obj.get("llm_response")
        if not isinstance(llm_resp, dict):
            results["items"].append(
                {"id": item_id, "skipped": True, "reason": "llm_response missing or not a dict"}
            )
            processed += 1
            continue

        model_to_summary = extract_model_summaries(llm_resp)
        # Require at least two models to form a ranking
        if len(model_to_summary) < 2:
            results["items"].append(
                {
                    "id": item_id,
                    "skipped": True,
                    "reason": "At least two response_en summaries are required",
                }
            )
            processed += 1
            continue

        diag_entries = extract_diagnosis_entries(obj)
        if not diag_entries:
            results["items"].append(
                {
                    "id": item_id,
                    "skipped": True,
                    "reason": "diagnosisLists missing or empty",
                }
            )
            processed += 1
            continue

        reference = summarize_diagnosis_reference(diag_entries)

        print(f"[item:{item_id}] ranking inputs: {list(model_to_summary.keys())}")

        openai_rank_raw = (
            call_openai_rank_dx(item_id, device_type, reference, model_to_summary) if do_openai else None
        )
        bedrock_rank_raw = (
            call_bedrock_rank_dx(item_id, device_type, reference, model_to_summary) if do_bedrock else None
        )

        openai_rank = _ensure_rank_reasons_nonempty("openai", openai_rank_raw)
        bedrock_rank = _ensure_rank_reasons_nonempty("bedrock", bedrock_rank_raw)

        results["items"].append(
            {
                "id": item_id,
                "deviceType": device_type,
                "ranking": {"openai": openai_rank, "bedrock": bedrock_rank},
            }
        )
        # Readability ranking for the same summaries
        read_openai = call_openai_rank_readability(item_id, model_to_summary) if do_openai else None
        read_bedrock = call_bedrock_rank_readability(item_id, model_to_summary) if do_bedrock else None

        # Append readability results as a separate section per item
        results["items"][-1]["readability_ranking"] = {
            "openai": _ensure_rank_reasons_nonempty("openai", read_openai),
            "bedrock": _ensure_rank_reasons_nonempty("bedrock", read_bedrock),
        }
        processed += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote ranking results for {processed} item(s) to {output_path}")


if __name__ == "__main__":
    main()


