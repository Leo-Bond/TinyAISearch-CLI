# TinyAISearch CLI

TinyAISearch 现在是一个纯命令行的 AI 搜索问答工具，保留了原项目的搜索与召回算法链路，去掉了前端页面、HTTP 接口、Docker/Nginx 部署壳子。

当前版本聚焦这条核心流程：

`问题理解 -> 搜索规划 -> 搜索引擎查询 -> 网页抓取 -> V1/V2 召回 -> 大模型生成 -> 引用输出`

## 项目结构

```text
.
├── .env.example               # 配置模板
├── cli_search.py              # 命令行入口
├── judge_eval.py              # LLM-as-a-Judge 评测脚本
├── requirements.txt           # Python 依赖
├── data/                      # 本地 sqlite 数据与配置
└── utils/
    ├── config_manager.py      # 配置读取
    ├── crawl_web.py           # 网页抓取与正文提取
    ├── database.py            # sqlite 持久化
    ├── keywords_extract.py    # 查询理解与搜索规划
    ├── pages_retrieve.py      # V2 网页级召回
    ├── response.py            # 回答生成
    ├── retrieval.py           # V1 召回调度
    ├── retrieval_method.py    # BM25 / 相似度 / RRF / Rerank
    └── search_web.py          # 搜索引擎调用
```

## 检索模式

### V1

V1 是传统 chunk 级 RAG：

- 先把网页正文切成文本块
- 用 Embedding 相似度检索候选 chunk
- 可选叠加 BM25、多路召回、RRF 融合
- 最后用 Rerank 精排

适合更细粒度地命中网页中的局部段落。

### V2

V2 是网页级召回：

- 不先切 chunk
- 直接对整页内容计算 Embedding 分数与 BM25 分数
- 融合后对网页整体排序
- 只保留少量高质量页面作为上下文

适合开放网页搜索场景，能保留更完整的页面语义。

## 环境要求

- Python 3.10+
- 一个可用的 OpenAI 兼容 LLM 服务
- 一个可用的 Embedding 服务
- 如果使用 V1，还需要可用的 Rerank 服务

## 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置方式

程序现在按下面优先级读取配置：

1. 当前 shell 环境变量
2. 项目根目录下的 `.env`
3. `data/config.db` 中的历史配置

推荐直接使用 `.env`。

最低要求：

- `llm_model_name`
- `llm_base_url`
- `llm_api_key`
- `embedding_model_name`
- `embedding_base_url`
- `embedding_api_key`
- `retrieval_version`，推荐 `v2`

如果使用 `v1`，还需要：

- `rerank_model_name`
- `rerank_base_url`
- `rerank_api_key`

### 推荐方式：使用 `.env`

先复制模板：

```bash
cp .env.example .env
```

然后编辑 `.env`，至少填写下面这些值：

- `LLM_MODEL_NAME`
- `LLM_BASE_URL`
- `LLM_API_KEY`
- `EMBEDDING_MODEL_NAME`
- `EMBEDDING_BASE_URL`
- `EMBEDDING_API_KEY`
- `RETRIEVAL_VERSION`

如果使用 `V1`，还需要填写：

- `RERANK_MODEL_NAME`
- `RERANK_BASE_URL`
- `RERANK_API_KEY`

一个最小 `v2` 示例：

```env
RETRIEVAL_VERSION=v2
RETRIEVAL_QUALITY=high

LLM_MODEL_NAME=your-llm-model
LLM_BASE_URL=https://your-llm-endpoint/v1
LLM_API_KEY=your-llm-key

EMBEDDING_MODEL_NAME=your-embedding-model
EMBEDDING_BASE_URL=https://your-embedding-endpoint/v1/embeddings
EMBEDDING_API_KEY=your-embedding-key

GOOGLE_SEARCH_ENABLED=false
```

### 兼容方式：写入 sqlite

如果你已经有历史 `config.db`，程序也会继续读取。下面示例会写入一套 `v2` 配置：

```bash
python - <<'PY'
import utils.database as db

db.create_tables()
db.save_settings({
    "retrieval_version": "v2",
    "retrieval_quality": "high",
    "llm_model_name": "your-llm-model",
    "llm_base_url": "https://your-llm-endpoint/v1",
    "llm_api_key": "your-llm-key",
    "embedding_model_name": "your-embedding-model",
    "embedding_base_url": "https://your-embedding-endpoint/v1/embeddings",
    "embedding_api_key": "your-embedding-key",
    "google_search_enabled": "false",
    "google_api_key": "",
    "google_cse_id": "",
})
print("config saved")
PY
```

## 命令行使用

### 联网搜索问答

```bash
python cli_search.py "OpenAI 最近有什么新动态"
```

### 关闭联网搜索

```bash
python cli_search.py "解释一下 RAG" --no-web
```

### 输出引用来源

```bash
python cli_search.py "苹果最新财报重点" --show-refs
```

### 只输出最终回答

```bash
python cli_search.py "OpenAI 最近有什么新动态" --answer-only
```

### 指定用户或复用会话

```bash
python cli_search.py "继续总结上一个问题" --user-id alice
python cli_search.py "继续追问" --session-id <session_id>
```

## LLM-as-a-Judge 评测

准备一个问题文件，例如 `questions.json`：

```json
[
  {"question": "OpenAI 最近有什么新动态"},
  {"question": "RAG 和 Fine-tuning 有什么区别", "no_web": true}
]
```

运行评测：

```bash
python judge_eval.py questions.json --output judge_results.json --answer-only
```

如果你没有单独的 judge 模型，脚本会默认复用 `LLM_*` 配置。
如果你想单独指定评审模型，可以在 `.env` 中额外填写：

```env
JUDGE_MODEL_NAME=
JUDGE_BASE_URL=
JUDGE_API_KEY=
```

## 输出说明

命令行运行时会打印三类信息：

- `[process]`：搜索阶段进度
- `[answer]`：流式生成的回答正文
- `[references]`：最终引用来源

回答与引用会保存在本地 sqlite：

- `data/chat_history.db`
- `data/config.db`

## 常见问题

### 1. 提示“系统未配置”

说明 `.env` 和 `data/config.db` 里都缺少必要模型配置。优先检查 `.env` 是否填写完整。

### 2. V1 无法运行

说明缺少 rerank 配置，或者 rerank 服务不可用。V1 依赖 rerank，V2 不依赖。

### 3. 想研究算法主链路，先看哪些文件

推荐顺序：

1. `cli_search.py`
2. `utils/search_web.py`
3. `utils/keywords_extract.py`
4. `utils/crawl_web.py`
5. `utils/retrieval.py`
6. `utils/pages_retrieve.py`
7. `utils/response.py`

## 当前版本说明

本仓库当前只保留命令行版本与搜索算法核心模块，不再包含：

- Vue 前端
- FastAPI 服务层
- Docker / Compose / Nginx 部署文件
- Web API 文档
