import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from gauss_api import GaussAPI
from gausso_api import GaussOAPI


# ------------------------------ IO utilities ------------------------------ #


def load_json_any(path: str) -> Any:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------- Data normalization --------------------------- #


def is_missing_or_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, dict)):
        return len(value) == 0
    if isinstance(value, str):
        return len(value.strip()) == 0
    return False


def extract_operation_history_obj(operation_history: Any) -> Optional[Any]:
    if operation_history is None:
        return None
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
                if isinstance(candidate, dict) and "operationHistory" in candidate:
                    nested = candidate.get("operationHistory")
                    if not is_missing_or_empty(nested):
                        return nested
                if not is_missing_or_empty(candidate):
                    return candidate
        if not is_missing_or_empty(operation_history):
            return operation_history
    return None


def normalize_entries(op_data: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if isinstance(op_data, list):
        for item in op_data:
            if not isinstance(item, dict):
                continue
            pid = item.get("product_id") or item.get("id") or item.get("device_id")
            llm_resp = item.get("llm_response")
            raw = item.get("raw_history") or item.get("history") or item.get("op_history") or item.get("operation_history")
            if pid and llm_resp is not None:
                entries.append({
                    "product_id": str(pid),
                    "llm_response": llm_resp,
                    "raw": raw,
                    "operation_history": item.get("operation_history") or item.get("op_history") or item.get("history") or item.get("raw_history"),
                    "_src": item,
                })
    elif isinstance(op_data, dict):
        if "items" in op_data and isinstance(op_data["items"], list):
            for item in op_data["items"]:
                if not isinstance(item, dict):
                    continue
                pid = item.get("product_id") or item.get("id") or item.get("device_id")
                llm_resp = item.get("llm_response")
                raw = item.get("raw_history") or item.get("history") or item.get("op_history") or item.get("operation_history")
                if pid and llm_resp is not None:
                    entries.append({
                        "product_id": str(pid),
                        "llm_response": llm_resp,
                        "raw": raw,
                        "operation_history": item.get("operation_history") or item.get("op_history") or item.get("history") or item.get("raw_history"),
                        "_src": item,
                    })
        else:
            for k, v in op_data.items():
                if isinstance(v, dict) and ("llm_response" in v or "summary" in v):
                    llm_resp = v.get("llm_response") or v.get("summary")
                    raw = v.get("raw_history") or v.get("history") or v.get("op_history") or v.get("operation_history")
                    entries.append({
                        "product_id": str(k),
                        "llm_response": llm_resp,
                        "raw": raw,
                        "operation_history": v.get("operation_history") or v.get("op_history") or v.get("history") or v.get("raw_history"),
                        "_src": v,
                    })
    return entries


def extract_model_responses_en(llm_response: Any) -> Dict[str, str]:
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
        op_hist = payload.get("op_history_response")
        text: Optional[str] = None
        if isinstance(op_hist, dict) and isinstance(op_hist.get("response_en"), str):
            text = op_hist.get("response_en")
        if text is None and isinstance(payload.get("response_en"), str):
            text = payload.get("response_en")
        if isinstance(text, str) and text.strip():
            out[short] = text.strip()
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


# ----------------------------- LLM ranking prompt -------------------------- #


LLM_RANK_SYSTEM_PROMPT = (
    "You compare and rank multiple model summaries. Use ENGLISH ONLY in all outputs. Do NOT include any Korean or non-English text. "
    "Given the original operation history and the provided English summaries (response_en), "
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


# ------------------------------ Gauss/Gausso ------------------------------- #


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
        if isinstance(resp.get("content"), str):
            return json.loads(resp.get("content"))
        return None
    except Exception as e:
        print(f"[{product_id}] Parse error: {e}")
        return {"error": f"parse_failed: {e}"}


def call_gauss_rank(
    product_id: str,
    raw_history: Any,
    model_to_summary: Dict[str, str],
    operation_history: Any = None,
) -> Optional[Dict[str, Any]]:
    access_key = os.getenv("GAUSS_ACCESS_KEY")
    secret_key = os.getenv("GAUSS_SECRET_KEY")
    if not access_key or not secret_key:
        print(f"[{product_id}] Gauss rank skipped: GAUSS_ACCESS_KEY/GAUSS_SECRET_KEY not set")
        return None
    try:
        client = GaussAPI(access_key, secret_key)
        content = f"{LLM_RANK_SYSTEM_PROMPT}\n\n" + build_rank_user_prompt(product_id, raw_history, model_to_summary, operation_history=operation_history)
        print(f"[{product_id}] Gauss rank: calling gauss ...")
        resp = client.chat_completion(content, temperature=0)
        result = _parse_gauss_like_response(product_id, resp)
        print(f"[{product_id}] Gauss rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Gauss rank failed: {e}")
        return {"error": f"gauss_rank_failed: {e}"}


def call_gausso_rank(
    product_id: str,
    raw_history: Any,
    model_to_summary: Dict[str, str],
    operation_history: Any = None,
) -> Optional[Dict[str, Any]]:
    access_key = os.getenv("GAUSSO_ACCESS_KEY")
    secret_key = os.getenv("GAUSSO_SECRET_KEY")
    if not access_key or not secret_key:
        print(f"[{product_id}] Gausso rank skipped: GAUSSO_ACCESS_KEY/GAUSSO_SECRET_KEY not set")
        return None
    try:
        client = GaussOAPI(access_key, secret_key)
        content = f"{LLM_RANK_SYSTEM_PROMPT}\n\n" + build_rank_user_prompt(product_id, raw_history, model_to_summary, operation_history=operation_history)
        print(f"[{product_id}] Gausso rank: calling gausso ...")
        resp = client.chat_completion(content, temperature=0)
        result = _parse_gauss_like_response(product_id, resp)
        print(f"[{product_id}] Gausso rank: done")
        return result
    except Exception as e:
        print(f"[{product_id}] Gausso rank failed: {e}")
        return {"error": f"gausso_rank_failed: {e}"}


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


# ----------------------------------- Main ---------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate operation history summaries using Gauss/Gausso ranking and merge with existing results.")
    parser.add_argument("--input", default="op_history_gausso.json", help="Input JSON file containing llm_response per product")
    parser.add_argument("--base", default="evaluation_result_op_history.json", help="Existing results JSON to merge into")
    parser.add_argument("--output", default="evaluation_result_op_history_gauss.json", help="Path to write merged evaluation results JSON")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of products to evaluate (0=all)")
    parser.add_argument("--skip-gauss", action="store_true", help="Skip Gauss rank calls")
    parser.add_argument("--skip-gausso", action="store_true", help="Skip Gausso rank calls")
    args = parser.parse_args()

    input_path = args.input
    base_path = args.base
    output_path = args.output
    limit = args.limit
    do_gauss = not args.skip_gauss
    do_gausso = not args.skip_gausso

    op_data = load_json_any(input_path)
    if op_data is None:
        print(f"Input file not found or invalid JSON: {input_path}", file=sys.stderr)
        sys.exit(1)

    base_results = load_json_any(base_path)
    if not isinstance(base_results, dict) or not isinstance(base_results.get("items"), list):
        base_results = {"items": []}
    items_list: List[Dict[str, Any]] = base_results.get("items", [])
    id_to_entry: Dict[str, Dict[str, Any]] = {}
    for entry in items_list:
        if isinstance(entry, dict):
            entry_id = str(entry.get("product_id") or entry.get("id") or "")
            if entry_id:
                id_to_entry[entry_id] = entry

    entries = normalize_entries(op_data)
    if not entries:
        print("No entries with llm_response found in input.", file=sys.stderr)
        sys.exit(1)

    processed = 0
    for entry in entries:
        if limit and processed >= limit:
            break
        product_id = entry.get("product_id") or f"index_{processed}"
        operation_history = entry.get("operation_history")
        if operation_history is None or (isinstance(operation_history, list) and len(operation_history) == 0):
            print(f"[item:{product_id}] skipped: operation_history missing or empty")
            processed += 1
            continue

        if is_missing_or_empty(operation_history):
            print(f"[item:{product_id}] skipped: operation_history missing or empty")
            processed += 1
            continue

        model_to_summary: Dict[str, str] = {}
        if isinstance(entry.get("llm_response"), dict):
            model_to_summary = extract_model_responses_en(entry.get("llm_response"))

        if not model_to_summary or len(model_to_summary) < 2:
            print(f"[item:{product_id}] skipped: need at least two model summaries for ranking")
            processed += 1
            continue

        print(f"[item:{product_id}] ranking inputs: {list(model_to_summary.keys())}")

        gauss_rank_raw = call_gauss_rank(product_id, operation_history, model_to_summary, operation_history=operation_history) if do_gauss else None
        gausso_rank_raw = call_gausso_rank(product_id, operation_history, model_to_summary, operation_history=operation_history) if do_gausso else None

        gauss_rank = _ensure_rank_reasons_nonempty("gauss", gauss_rank_raw)
        gausso_rank = _ensure_rank_reasons_nonempty("gausso", gausso_rank_raw)

        # Merge into existing entry or create new
        out_entry = id_to_entry.get(str(product_id))
        if not out_entry:
            out_entry = {"product_id": str(product_id)}
            items_list.append(out_entry)
            id_to_entry[str(product_id)] = out_entry

        ranking_obj = out_entry.get("ranking") or {}
        if gauss_rank is not None:
            ranking_obj["gauss"] = gauss_rank
        if gausso_rank is not None:
            ranking_obj["gausso"] = gausso_rank
        out_entry["ranking"] = ranking_obj

        processed += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"items": items_list}, f, ensure_ascii=False, indent=2)

    print(f"Wrote merged evaluation results for {processed} item(s) to {output_path}")


if __name__ == "__main__":
    main()


