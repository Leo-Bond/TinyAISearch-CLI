import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from typing import Any

from openai import OpenAI

from cli_search import configure_output, execute_query
from utils.config_manager import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TinyAISearch 的 LLM-as-a-Judge 评测脚本。")
    parser.add_argument("input", help="评测问题文件，支持 JSON。")
    parser.add_argument(
        "--output",
        default="judge_results.json",
        help="评测结果输出文件，默认 judge_results.json",
    )
    parser.add_argument(
        "--answer-only",
        action="store_true",
        help="运行被测系统时隐藏中间日志。",
    )
    return parser.parse_args()


def load_questions(path: str) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("输入文件必须是 JSON 数组。")
    normalized = []
    for item in data:
        if isinstance(item, str):
            normalized.append({"question": item})
        elif isinstance(item, dict) and item.get("question"):
            normalized.append(item)
        else:
            raise ValueError("每个条目必须是字符串问题或包含 question 字段的对象。")
    return normalized


def build_judge_prompt(
    question: str,
    answer: str,
    context: Any,
    references: list[dict[str, str]],
    reference_answer: str | None = None,
) -> str:
    prompt = {
        "question": question,
        "system_answer": answer,
        "retrieved_context": context,
        "references": references,
    }
    if reference_answer:
        prompt["reference_answer"] = reference_answer

    return f"""
你是一个严格的搜索问答系统评测员。请评估给定回答的质量。

评分维度：
1. correctness：事实正确性
2. completeness：是否完整回答问题
3. relevance：是否紧扣用户问题
4. groundedness：是否基于检索上下文，没有明显编造
5. citation_quality：引用是否能支持回答结论

每项使用 1-5 分：
1 = 很差，5 = 很好

输入数据：
{json.dumps(prompt, ensure_ascii=False, indent=2)}

请严格输出 JSON：
{{
  "correctness": {{"score": 1-5, "reason": "..."}},
  "completeness": {{"score": 1-5, "reason": "..."}},
  "relevance": {{"score": 1-5, "reason": "..."}},
  "groundedness": {{"score": 1-5, "reason": "..."}},
  "citation_quality": {{"score": 1-5, "reason": "..."}},
  "overall_score": 1-5,
  "summary": "..."
}}
"""


def get_judge_client() -> tuple[OpenAI, str]:
    api_key = config.get("judge_api_key") or config.get("llm_api_key")
    base_url = config.get("judge_base_url") or config.get("llm_base_url")
    model_name = config.get("judge_model_name") or config.get("llm_model_name")
    if not all([api_key, base_url, model_name]):
        raise SystemExit("Judge 模型配置不完整，请在 .env 中填写 JUDGE_* 或复用 LLM_*。")
    return OpenAI(api_key=api_key, base_url=base_url, timeout=60.0), model_name


def judge_once(
    client: OpenAI,
    model_name: str,
    question: str,
    answer: str,
    context: Any,
    references: list[dict[str, str]],
    reference_answer: str | None = None,
) -> dict[str, Any]:
    prompt = build_judge_prompt(question, answer, context, references, reference_answer)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "你是严格的评测员，只输出合法 JSON。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def summarize_scores(results: list[dict[str, Any]]) -> dict[str, float]:
    metrics = ["correctness", "completeness", "relevance", "groundedness", "citation_quality"]
    summary = {}
    for metric in metrics:
        values = [item["judge"][metric]["score"] for item in results if "judge" in item]
        if values:
            summary[f"avg_{metric}"] = round(mean(values), 3)
    overall_values = [item["judge"]["overall_score"] for item in results if "judge" in item]
    if overall_values:
        summary["avg_overall_score"] = round(mean(overall_values), 3)
    return summary


async def main() -> None:
    args = parse_args()
    configure_output(args.answer_only)
    questions = load_questions(args.input)

    warmup = await execute_query(
        query=questions[0]["question"],
        user_id="judge_runner",
        no_web=questions[0].get("no_web", False),
        answer_only=args.answer_only,
        persist=False,
    )
    client, model_name = get_judge_client()

    results = []
    first_judge = judge_once(
        client,
        model_name,
        warmup["query"],
        warmup["answer"],
        warmup["context"],
        warmup["references"],
        questions[0].get("reference_answer"),
    )
    results.append(
        {
            "question": warmup["query"],
            "answer": warmup["answer"],
            "references": warmup["references"],
            "judge": first_judge,
        }
    )

    for item in questions[1:]:
        run_result = await execute_query(
            query=item["question"],
            user_id="judge_runner",
            no_web=item.get("no_web", False),
            answer_only=args.answer_only,
            persist=False,
        )
        judge_result = judge_once(
            client,
            model_name,
            run_result["query"],
            run_result["answer"],
            run_result["context"],
            run_result["references"],
            item.get("reference_answer"),
        )
        results.append(
            {
                "question": run_result["query"],
                "answer": run_result["answer"],
                "references": run_result["references"],
                "judge": judge_result,
            }
        )

    output = {
        "summary": summarize_scores(results),
        "results": results,
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
    print(f"saved to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
