import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from gauss_api import GaussAPI
from gausso_api import GaussOAPI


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
    """Return map of provided model keys to their analytics_response.response_en texts.

    Expected keys under llm_response: original_response, openai_response, gemma_response,
    llama_response, qwen_response, amazon_response, gauss_response, gausso_response.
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


# ------------------------------- LLM prompts -------------------------------- #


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


# ---------------------------- Gauss/Gausso calls ---------------------------- #


def _parse_gauss_like_response(product_id: str, resp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    try:
        if not isinstance(resp, dict):
            return None
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return json.loads(content)
        # Some servers may return { content: "..." }
        if isinstance(resp.get("content"), str):
            return json.loads(resp.get("content"))
        return None
    except Exception as e:
        print(f"[{product_id}] Parse error: {e}")
        return {"error": f"parse_failed: {e}"}


def call_gauss_rank_dx(
    product_id: str,
    device_type: Optional[str],
    reference: Dict[str, Any],
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    access_key = os.getenv("GAUSS_ACCESS_KEY")
    secret_key = os.getenv("GAUSS_SECRET_KEY")
    if not access_key or not secret_key:
        print(f"[{product_id}] Gauss DX rank skipped: GAUSS_ACCESS_KEY/GAUSS_SECRET_KEY not set")
        return None
    try:
        client = GaussAPI(access_key, secret_key)
        content = (
            f"{LLM_RANK_DX_SYSTEM_PROMPT}\n\n" +
            build_rank_dx_user_prompt(product_id, device_type, reference, model_to_summary)
        )
        print(f"[{product_id}] Gauss DX rank: calling gauss ...")
        resp = client.chat_completion(content, temperature=0)
        result = _parse_gauss_like_response(product_id, resp)
        print(f"[{product_id}] Gauss DX rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Gauss DX rank failed: {e}")
        return {"error": f"gauss_dx_rank_failed: {e}"}


def call_gausso_rank_dx(
    product_id: str,
    device_type: Optional[str],
    reference: Dict[str, Any],
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    access_key = os.getenv("GAUSSO_ACCESS_KEY")
    secret_key = os.getenv("GAUSSO_SECRET_KEY")
    if not access_key or not secret_key:
        print(f"[{product_id}] Gausso DX rank skipped: GAUSSO_ACCESS_KEY/GAUSSO_SECRET_KEY not set")
        return None
    try:
        client = GaussOAPI(access_key, secret_key)
        content = (
            f"{LLM_RANK_DX_SYSTEM_PROMPT}\n\n" +
            build_rank_dx_user_prompt(product_id, device_type, reference, model_to_summary)
        )
        print(f"[{product_id}] Gausso DX rank: calling gausso ...")
        resp = client.chat_completion(content, temperature=0)
        result = _parse_gauss_like_response(product_id, resp)
        print(f"[{product_id}] Gausso DX rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Gausso DX rank failed: {e}")
        return {"error": f"gausso_dx_rank_failed: {e}"}


def call_gauss_rank_readability(
    product_id: str,
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    access_key = os.getenv("GAUSS_ACCESS_KEY")
    secret_key = os.getenv("GAUSS_SECRET_KEY")
    if not access_key or not secret_key:
        print(f"[{product_id}] Gauss READ rank skipped: GAUSS_ACCESS_KEY/GAUSS_SECRET_KEY not set")
        return None
    try:
        client = GaussAPI(access_key, secret_key)
        content = (
            f"{LLM_RANK_READ_SYSTEM_PROMPT}\n\n" +
            build_readability_rank_user_prompt(product_id, model_to_summary)
        )
        print(f"[{product_id}] Gauss READ rank: calling gauss ...")
        resp = client.chat_completion(content, temperature=0)
        result = _parse_gauss_like_response(product_id, resp)
        print(f"[{product_id}] Gauss READ rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Gauss READ rank failed: {e}")
        return {"error": f"gauss_read_rank_failed: {e}"}


def call_gausso_rank_readability(
    product_id: str,
    model_to_summary: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    access_key = os.getenv("GAUSSO_ACCESS_KEY")
    secret_key = os.getenv("GAUSSO_SECRET_KEY")
    if not access_key or not secret_key:
        print(f"[{product_id}] Gausso READ rank skipped: GAUSSO_ACCESS_KEY/GAUSSO_SECRET_KEY not set")
        return None
    try:
        client = GaussOAPI(access_key, secret_key)
        content = (
            f"{LLM_RANK_READ_SYSTEM_PROMPT}\n\n" +
            build_readability_rank_user_prompt(product_id, model_to_summary)
        )
        print(f"[{product_id}] Gausso READ rank: calling gausso ...")
        resp = client.chat_completion(content, temperature=0)
        result = _parse_gauss_like_response(product_id, resp)
        print(f"[{product_id}] Gausso READ rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Gausso READ rank failed: {e}")
        return {"error": f"gausso_read_rank_failed: {e}"}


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
        description="Evaluate diagnosis summarization using Gauss/Gausso evaluators and merge into existing results."
    )
    parser.add_argument(
        "--input",
        default="analytics_gausso.json",
        help="Input analytics JSON with diagnosisLists and llm_response",
    )
    parser.add_argument(
        "--base",
        default="evaluation_result_diagnosis.json",
        help="Existing results JSON to merge into (will not be overwritten)",
    )
    parser.add_argument(
        "--output",
        default="evaluate_result_diagnosis_gauss.json",
        help="Path to write merged results JSON (with gauss/gausso)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of items (0=all)")
    parser.add_argument("--skip-gauss", action="store_true", help="Skip Gauss evaluator")
    parser.add_argument("--skip-gausso", action="store_true", help="Skip Gausso evaluator")
    args = parser.parse_args()

    input_path = args.input
    base_path = args.base
    output_path = args.output
    limit = args.limit
    do_gauss = not args.skip_gauss
    do_gausso = not args.skip_gausso

    data = load_json_any(input_path)
    if not isinstance(data, list):
        print(f"Input must be a JSON array: {input_path}", file=sys.stderr)
        sys.exit(1)

    base_results = load_json_any(base_path)
    if not isinstance(base_results, dict) or not isinstance(base_results.get("items"), list):
        base_results = {"items": []}
    items_list: List[Dict[str, Any]] = base_results.get("items", [])
    id_to_entry: Dict[str, Dict[str, Any]] = {}
    for entry in items_list:
        if isinstance(entry, dict):
            entry_id = str(entry.get("id") or "")
            if entry_id:
                id_to_entry[entry_id] = entry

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
            print(f"[{item_id}] skipped: llm_response missing or not a dict")
            processed += 1
            continue

        model_to_summary = extract_model_summaries(llm_resp)
        # Require at least two models to form a ranking
        if len(model_to_summary) < 2:
            print(f"[{item_id}] skipped: At least two response_en summaries are required")
            processed += 1
            continue

        diag_entries = extract_diagnosis_entries(obj)
        if not diag_entries:
            print(f"[{item_id}] skipped: diagnosisLists missing or empty")
            processed += 1
            continue

        reference = summarize_diagnosis_reference(diag_entries)

        print(f"[item:{item_id}] ranking inputs: {list(model_to_summary.keys())}")

        gauss_rank_raw = call_gauss_rank_dx(item_id, device_type, reference, model_to_summary) if do_gauss else None
        gausso_rank_raw = call_gausso_rank_dx(item_id, device_type, reference, model_to_summary) if do_gausso else None

        gauss_rank = _ensure_rank_reasons_nonempty("gauss", gauss_rank_raw)
        gausso_rank = _ensure_rank_reasons_nonempty("gausso", gausso_rank_raw)

        # Readability ranking for the same summaries
        read_gauss_raw = call_gauss_rank_readability(item_id, model_to_summary) if do_gauss else None
        read_gausso_raw = call_gausso_rank_readability(item_id, model_to_summary) if do_gausso else None

        read_gauss = _ensure_rank_reasons_nonempty("gauss", read_gauss_raw)
        read_gausso = _ensure_rank_reasons_nonempty("gausso", read_gausso_raw)

        # Merge into existing entry or create new
        entry = id_to_entry.get(item_id)
        if not entry:
            entry = {"id": item_id, "deviceType": device_type, "ranking": {}, "readability_ranking": {}}
            items_list.append(entry)
            id_to_entry[item_id] = entry
        if device_type and not entry.get("deviceType"):
            entry["deviceType"] = device_type

        ranking = entry.get("ranking") or {}
        if gauss_rank is not None:
            ranking["gauss"] = gauss_rank
        if gausso_rank is not None:
            ranking["gausso"] = gausso_rank
        entry["ranking"] = ranking

        readability_ranking = entry.get("readability_ranking") or {}
        if read_gauss is not None:
            readability_ranking["gauss"] = read_gauss
        if read_gausso is not None:
            readability_ranking["gausso"] = read_gausso
        entry["readability_ranking"] = readability_ranking

        processed += 1

    # Write merged results
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"items": items_list}, f, ensure_ascii=False, indent=2)

    print(f"Wrote merged results for {processed} item(s) to {output_path}")


if __name__ == "__main__":
    main()


