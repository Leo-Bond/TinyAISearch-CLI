import argparse
import contextlib
import io
import json
import logging
from typing import Any, List, Tuple

from langchain_core.documents import Document

import utils.database as db
from utils.config_manager import config
from utils.crawl_web import Crawl
from utils.pages_retrieve import Retrieval_v2
from utils.response import generate, search_generate
from utils.retrieval import Retrieval_v1
from utils.search_web import Search


logging.basicConfig(
    format="%(levelname)s (%(asctime)s): %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)

def get_and_clean_history(session_id: str) -> List[dict]:
    history_messages = db.get_messages(session_id)
    cleaned_history = []
    for msg in history_messages:
        if msg.get("role") == "assistant":
            try:
                content_data = json.loads(msg["content"])
                cleaned_history.append(
                    {"role": "assistant", "content": content_data.get("text", "")}
                )
            except (json.JSONDecodeError, TypeError):
                cleaned_history.append(msg)
        else:
            cleaned_history.append(msg)
    return cleaned_history[:-1] if cleaned_history else []


def collect_references(context) -> List[dict]:
    all_pages = []
    if isinstance(context, dict):
        for results in context.values():
            all_pages.extend(results)
    else:
        for item in context:
            if isinstance(item, Document):
                all_pages.append(
                    {
                        "title": item.metadata.get("title", ""),
                        "link": item.metadata.get("url", ""),
                    }
                )
            elif isinstance(item, dict):
                all_pages.append(item)

    unique_refs = []
    seen = set()
    for page in all_pages:
        title = page.get("title")
        link = page.get("link")
        if not title or not link:
            continue
        key = (title, link)
        if key in seen:
            continue
        seen.add(key)
        unique_refs.append({"title": title, "link": link})
    return unique_refs


def ensure_session(session_id: str | None, user_id: str, query: str) -> str:
    if session_id:
        return session_id
    created = db.create_session(user_id=user_id, title=query[:50])
    if not created:
        raise RuntimeError("创建新会话失败")
    return created


def stream_answer(generator, print_output: bool = True) -> str:
    answer = ""
    if generator:
        for chunk in generator:
            chunk_str = chunk.decode("utf-8", errors="ignore")
            answer += chunk_str
            if print_output:
                print(chunk_str, end="", flush=True)
    if print_output:
        print()
    return answer


def run_no_web(
    query: str, history: List[dict], answer_only: bool = False
) -> Tuple[str, List[dict], Any]:
    if not answer_only:
        print("[process] 不联网搜索，直接生成回答...")
    answer = stream_answer(generate(query, chat_history=history), print_output=not answer_only)
    return answer, [], []

async def run_with_web_async(
    query: str, history: List[dict], answer_only: bool = False
) -> Tuple[str, List[dict], Any]:
    search_instance = Search()
    search_plan_data, search_results = await search_instance.search(
        query, chat_history=history
    )

    if not search_plan_data:
        if not answer_only:
            print("[process] 该问题不需要搜索，直接回答...")
        answer = stream_answer(generate(query, chat_history=history), print_output=not answer_only)
        return answer, [], []

    plan = search_plan_data.get("search_plan", {})
    foundational_queries = plan.get("foundational_queries", [])
    expansion_queries = plan.get("expansion_deep_dive_queries", [])
    if not (foundational_queries or expansion_queries):
        if not answer_only:
            print("[process] 该问题不需要搜索，直接回答...")
        answer = stream_answer(generate(query, chat_history=history), print_output=not answer_only)
        return answer, [], []

    key_entities = search_plan_data.get("query_analysis", {}).get("key_entities", [])
    if not answer_only:
        print(f"[process] 搜索关键词: {key_entities}")

    crawler = Crawl()
    try:
        web_pages = crawler.crawl(search_results)
    finally:
        crawler.close()

    total_pages = sum(len(v) for v in web_pages.values())
    if not answer_only:
        print(f"[process] 搜索完成，找到 {total_pages} 个网页。")

    retrieval_version = config.get("retrieval_version", "v2")
    if not answer_only:
        print(f"[process] 当前检索模式: {retrieval_version}")
    if retrieval_version == "v2":
        retrieval_v2 = Retrieval_v2()
        try:
            context = retrieval_v2.retrieve(search_plan_data, web_pages)
        finally:
            retrieval_v2.close()
    else:
        retrieval_v1 = Retrieval_v1()
        all_web_pages = [page for pages in web_pages.values() for page in pages]
        context = retrieval_v1.retrieve(
            queries=[query], search_plan_data=search_plan_data, web_pages=all_web_pages
        )

    answer = stream_answer(
        search_generate(query, context, search_plan_data, chat_history=history),
        print_output=not answer_only,
    )
    references = collect_references(context)
    return answer, references, context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TinyAISearch 命令行入口，复用原有搜索与召回算法。"
    )
    parser.add_argument("query", nargs="?", help="要提问的问题")
    parser.add_argument("--user-id", default="cli_user", help="会话归属用户")
    parser.add_argument("--session-id", help="复用已有会话 ID")
    parser.add_argument(
        "--no-web", action="store_true", help="关闭联网搜索，直接调用回答模型"
    )
    parser.add_argument(
        "--show-refs", action="store_true", help="在回答结束后打印参考来源"
    )
    parser.add_argument(
        "--answer-only", action="store_true", help="仅输出最终回答，隐藏进度和日志"
    )
    return parser.parse_args()


def configure_output(answer_only: bool) -> None:
    if not answer_only:
        return
    logging.disable(logging.CRITICAL)


def initialize_runtime() -> None:
    db.create_tables()
    config.initialize_config()
    if not config.is_configured():
        raise SystemExit("系统未配置。请先在 data/config.db 中写入模型配置。")


async def execute_query(
    query: str,
    user_id: str = "cli_user",
    session_id: str | None = None,
    no_web: bool = False,
    answer_only: bool = False,
    persist: bool = True,
) -> dict:
    initialize_runtime()
    real_session_id = ensure_session(session_id, user_id, query)
    if persist:
        db.add_message(real_session_id, "user", query)
    history = get_and_clean_history(real_session_id)

    if no_web:
        answer, references, context = run_no_web(query, history, answer_only=answer_only)
    else:
        answer, references, context = await run_with_web_async(
            query, history, answer_only=answer_only
        )

    if persist:
        final_db_content = {"text": answer, "references": references}
        db.add_message(real_session_id, "assistant", json.dumps(final_db_content, ensure_ascii=False))

    return {
        "query": query,
        "answer": answer,
        "references": references,
        "context": context,
        "session_id": real_session_id,
    }


async def main() -> None:
    args = parse_args()
    configure_output(args.answer_only)
    query = args.query or input("请输入问题: ").strip()
    if not query:
        raise SystemExit("问题不能为空。")

    if args.answer_only:
        suppress_ctx = contextlib.ExitStack()
        suppress_ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
        suppress_ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))
    else:
        suppress_ctx = contextlib.nullcontext()

    with suppress_ctx:
        try:
            if not args.no_web and not args.answer_only:
                print("[process] 正在分析问题...")
            result = await execute_query(
                query=query,
                user_id=args.user_id,
                session_id=args.session_id,
                no_web=args.no_web,
                answer_only=args.answer_only,
                persist=True,
            )
            answer = result["answer"]
            references = result["references"]
            session_id = result["session_id"]
        except KeyboardInterrupt:
            raise SystemExit("\n已中止。")

    if args.answer_only:
        print(answer)
        if references and args.show_refs:
            print("\n[references]")
            for index, ref in enumerate(references, start=1):
                print(
                    json.dumps(
                        {"source_id": index, "title": ref["title"], "link": ref["link"]},
                        ensure_ascii=False,
                    )
                )
        return

    print(f"[session] {session_id}")
    if references and args.show_refs:
        print("[references]")
        for index, ref in enumerate(references, start=1):
            print(
                json.dumps(
                    {"source_id": index, "title": ref["title"], "link": ref["link"]},
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
