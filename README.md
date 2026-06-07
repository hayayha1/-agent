# 数字藏品智能问答 Agent

一个面向数字藏品（NFT / 数字艺术品）App 的**企业级智能问答 Agent**，基于 **Python + FastAPI**。
支持**文本 / 语音 / 图片**多模态输入、**多轮对话与上下文记忆**、**RAG 向量检索**、
**Function Calling 风格工具调用**，可回答藏品信息、市场价格、历史交易、活动公告、平台规则等问题，
并提供藏品推荐、资产查询与收藏/分享等辅助操作。

> **零依赖即可运行**：未配置任何 API Key 时，LLM / Embedding / ASR / TTS / OCR 全部自动降级为
> 内置的离线 Mock 实现，项目可直接启动、联调与跑通全部单元测试；配置 `OPENAI_API_KEY` 后无缝切换为在线能力。

---

## ✨ 功能特性

| 维度 | 能力 |
| --- | --- |
| 多模态输入 | 文本对话、语音（ASR/TTS）、图片（识别/OCR/理解） |
| 对话 | 多轮对话、按 session 的上下文记忆 |
| 知识来源 | 本地数据库、第三方行情 API、知识库（RAG 向量检索） |
| 业务能力 | 藏品信息/价格/交易、活动公告、平台规则 FAQ、推荐、资产查询、收藏、分享 |
| Agent | Function Calling 工具调用编排、工具注册表、调用链路 trace |
| 工程化 | 模块化架构、错误处理、权限校验、内容安全过滤、Docker 部署、单元测试 |

---

## 🏗️ 项目结构

```
RAG/
├── app/
│   ├── main.py                # FastAPI 入口（lifespan、异常处理、CORS、路由/前端挂载）
│   ├── static/index.html      # 内置交互式前端页面（访问 /app/）
│   ├── bootstrap.py           # 运行时装配：建表/种子/LLM/RAG/Agent/语音
│   ├── config.py              # pydantic-settings 配置（支持 auto 降级）
│   ├── dependencies.py        # FastAPI 依赖（取运行时组件）
│   ├── api/
│   │   ├── router.py          # 聚合 v1 路由
│   │   └── v1/                # chat / voice / vision / assets / health
│   ├── agent/
│   │   ├── core.py            # Agent 核心：Function Calling 编排循环
│   │   ├── memory.py          # 多轮对话记忆（可替换 Redis）
│   │   ├── prompts.py         # 系统提示词
│   │   └── tools/             # 工具：藏品/市场/资产/活动/知识库 + 注册表
│   ├── rag/
│   │   ├── embeddings.py      # Embedding（OpenAI / 本地哈希词袋）
│   │   ├── vector_store.py    # 向量库（内存 / pgvector）
│   │   ├── retriever.py       # 检索器（ingest / retrieve）
│   │   └── knowledge.py       # FAQ/规则/公告 种子语料
│   ├── llm/                   # LLM 抽象 + OpenAI 客户端 + 离线 Mock + 工厂
│   ├── voice/                 # ASR/TTS（通义 Paraformer/CosyVoice + OpenAI + 离线 Mock）
│   ├── vision/                # 藏品识别 + OCR + 图片综合理解
│   ├── db/                    # SQLAlchemy 引擎/模型/种子数据
│   ├── services/             # 业务服务（藏品/市场/资产/第三方 API）
│   ├── security/             # 认证鉴权 + 内容安全过滤
│   ├── schemas/              # Pydantic 请求/响应模型
│   └── utils/                # 日志 + 统一异常
├── tests/                     # pytest 单元/接口测试（30+ 用例）
├── scripts/                   # 种子脚本 + 示例调用客户端
├── Dockerfile
├── docker-compose.yml         # app + PostgreSQL(pgvector)
├── requirements.txt
├── .env.example
└── README.md
```

### 模块化架构图

```
                    ┌─────────────────────────────────────────────┐
   文本 / 语音 / 图片  │                  FastAPI 接口层               │
  ───────────────►  │   chat.py   voice.py   vision.py   assets.py │
                    └───────┬───────────┬───────────┬──────────────┘
                            │           │           │
                  ┌─────────▼───┐ ┌─────▼─────┐ ┌───▼──────────┐
                  │ Agent 核心   │ │ 语音模块   │ │  视觉模块     │
                  │ Function     │ │ ASR/TTS   │ │ 识别/OCR/理解 │
                  │ Calling 编排 │ └───────────┘ └──────────────┘
                  └──┬───────┬──┘
        ┌────────────┘       └─────────────┐
   ┌────▼─────┐  ┌──────────┐  ┌──────────▼───┐  ┌──────────────┐
   │ 多轮记忆  │  │ 工具注册表 │  │ RAG 检索器    │  │ 内容安全过滤   │
   └──────────┘  └────┬─────┘  └──────┬───────┘  └──────────────┘
                      │               │
         ┌────────────┼───────┐  ┌────▼─────┐
   ┌─────▼────┐ ┌─────▼────┐ ...│ 向量库     │
   │ 本地数据库 │ │第三方行情 │     │内存/pgvec │
   └──────────┘ └──────────┘     └──────────┘
```

---

## 🚀 快速开始（本地，零依赖离线运行）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. （可选）初始化数据库与种子数据；首次启动也会自动完成
python -m scripts.seed_data

# 3. 启动服务
uvicorn app.main:app --reload --port 8000

# 4. 打开页面
#    交互式前端：http://127.0.0.1:8000/app/
#    Swagger 文档：http://127.0.0.1:8000/docs
```

未配置 `OPENAI_API_KEY` 时自动使用离线 Mock，开箱即用。

### 🖥️ 交互式前端页面

浏览器打开 **http://127.0.0.1:8000/app/** 即可使用内置的可视化前端（由 FastAPI 同源托管，无需单独部署）：

- 💬 **智能问答**：多轮对话气泡，可展开查看每轮调用了哪些工具
- 🎙️ **语音**：浏览器直接录音或上传音频做语音对话；文本一键合成语音播放
- 🖼️ **图片**：上传图片做藏品识别 / OCR / 综合理解
- 🛍️ **藏品广场**：卡片浏览全部藏品，一键收藏 / 分享 / 追问
- 👜 **我的资产**：持仓盈亏与活动公告

> 顶部已默认填入演示令牌 `demo-user-token`。Swagger 文档页（/docs）也已内置 `Authorize` 按钮，填一次全局生效。

### 运行示例客户端

```bash
# 另开一个终端（服务需已启动）
python -m scripts.demo_client
```

将依次演示：文本多轮对话、RAG 问答、语音对话（ASR→Agent）、TTS、图片识别与理解。

---

## 🔌 API 一览

所有接口前缀为 `/api/v1`，需在请求头携带 `Authorization: Bearer demo-user-token`（演示令牌）。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/chat` | 文本多轮对话 |
| GET | `/chat/{session_id}/history` | 获取会话历史 |
| DELETE | `/chat/{session_id}` | 清空会话记忆 |
| POST | `/voice/asr` | 语音转文字（上传音频） |
| POST | `/voice/tts` | 文字转语音（返回音频流） |
| POST | `/voice/chat` | 语音对话（ASR → Agent） |
| POST | `/vision/ocr` | 海报/截图 OCR |
| POST | `/vision/recognize` | 藏品图片识别 |
| POST | `/vision/analyze` | 图片综合理解并回答 |
| GET | `/collectibles` `/collectibles/{id}` | 藏品列表/详情 |
| GET | `/assets/me` | 我的资产 |
| POST | `/assets/favorite` | 收藏藏品 |
| POST | `/assets/share` | 分享藏品 |
| GET | `/events` | 活动/公告列表 |

### 调用示例

```bash
# 文本对话
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Authorization: Bearer demo-user-token" \
  -H "Content-Type: application/json" \
  -d '{"message":"星空漫游者现在价格多少？"}'

# 语音转文字
curl -X POST http://127.0.0.1:8000/api/v1/voice/asr \
  -H "Authorization: Bearer demo-user-token" \
  -F "file=@sample.wav"

# 图片识别
curl -X POST http://127.0.0.1:8000/api/v1/vision/recognize \
  -H "Authorization: Bearer demo-user-token" \
  -F "file=@poster.png"
```

响应示例（chat）：

```json
{
  "session_id": "sess_ab12cd34ef56",
  "answer": "《星空漫游者 #001》当前市场价约 1280.0 CNY……",
  "tool_trace": [
    {"name": "get_market_price", "arguments": {"query": "星空漫游者现在价格多少？"}, "summary": "……"}
  ]
}
```

---

## 🧠 核心设计说明

### 1. Function Calling 编排（`app/agent/core.py`）
Agent 将 `系统提示 + 历史记忆 + 当前输入` 提交给 LLM；若模型返回工具调用，则执行工具、
把结果回填进消息流再次询问，直到产出最终回答（带最大步数保护）。所有调用链路记录在 `tool_trace`。

### 2. 工具体系（`app/agent/tools/`）
统一的 `Tool` 基类 + `ToolRegistry` 注册表，每个工具暴露 OpenAI 兼容的 JSON Schema。
内置 9 个工具：藏品信息、推荐、市场价格、历史交易、资产查询、收藏、分享、活动、知识库检索。

### 3. RAG 检索（`app/rag/`）
`Embedding（OpenAI/本地哈希词袋）+ 向量库（内存/pgvector）+ Retriever`。
启动时把 FAQ/规则/公告灌入向量库，`search_knowledge` 工具据此实现规则类问题问答。

### 4. 多模型可插拔与离线降级
`config.py` 中各能力支持 `auto` 模式：有 Key 用在线（OpenAI），无 Key 用离线 Mock。
LLM / Embedding / ASR / TTS / OCR 均通过工厂函数构建，互不耦合、可独立替换。

### 5. 安全与健壮性
- **权限校验**：`security/auth.py` 基于 Bearer Token 鉴权。
- **内容安全**：`security/content_filter.py` 对输入做敏感词拦截、对输出做脱敏。
- **错误处理**：`utils/errors.py` 统一业务异常，`main.py` 全局异常处理器返回标准 JSON。

---

## 🐳 Docker 部署

```bash
# 使用 docker-compose 一键启动（app + PostgreSQL/pgvector）
docker compose up --build

# 如需启用在线能力，先导出密钥再启动
export OPENAI_API_KEY=sk-xxx
docker compose up --build
```

- `app` 服务监听 `8000`，`db` 使用 `pgvector/pgvector:pg16` 镜像（内置 pgvector 扩展）。
- 启动后访问 `http://localhost:8000/docs`。

---

## 🧪 测试

```bash
pytest            # 运行全部单元/接口测试
pytest -v         # 详细输出
```

覆盖：健康检查、鉴权、文本对话与 Function Calling、多轮记忆、RAG 检索、
工具层、语音（ASR/TTS/语音对话）、视觉（OCR/识别/理解）、记忆管理。

---

## ⚙️ 启用在线能力（生产）

复制 `.env.example` 为 `.env`，按需填写。`.env.example` 内置三套方案（通义千问 / OpenAI / DeepSeek）。

### 推荐：阿里云通义千问（国内可用，含真实语音）

```env
OPENAI_API_KEY=sk-xxxxxx
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus            # 对话 + Function Calling（懂上下文指代）
VISION_MODEL=qwen-vl-plus      # 图片理解
EMBEDDING_PROVIDER=local       # 向量检索用本地（通义 embedding 协议不同）
# 通义真实语音（与千问共用同一个 Key）
ASR_PROVIDER=dashscope
TTS_PROVIDER=dashscope
ASR_MODEL=paraformer-realtime-v2   # 语音识别
TTS_MODEL=cosyvoice-v2             # 语音合成
TTS_VOICE=longxiaochun_v2
```

填好后重启服务即自动切换（`/api/v1/health` 的 `llm` 字段会变为 `openai`，表示走兼容接口）。

> ⚠️ 修改 `.env` 后需**重启**服务（`--reload` 只监控 `.py` 变化，不会因 `.env` 变化重载）。

### 能力对照表

| 能力 | 离线（默认 Mock） | 在线（通义/OpenAI） |
| --- | --- | --- |
| LLM / Function Calling | 关键词路由 | 千问 qwen-plus / GPT |
| Embedding / 向量库 | 本地哈希词袋 + 内存余弦 | OpenAI Embedding / pgvector |
| ASR 语音识别 | 占位转写 | **通义 Paraformer** / Whisper |
| TTS 语音合成 | 生成 WAV 提示音 | **通义 CosyVoice** / OpenAI TTS |
| 图片理解 | 规则合成（识别+OCR） | 千问 qwen-vl / GPT-4o |
| OCR | 占位 | tesseract（本地） |

> 关于幻觉：大模型可能脑补数据库中不存在的细节（如虚构获奖经历）。系统提示已要求“以工具返回为准、不编造”，但价格、交易等关键数据请始终以工具结果为准。

---

## 🧬 增强型工业级 RAG（含 Graph RAG）

在不破坏现有任何模块的前提下，`app/rag/` 已升级为生产就绪的增强型 RAG 子系统，并原生引入知识图谱增强。

### 能力总览
- **三路并行召回**：向量(Qdrant→InMemory) + BM25(rank_bm25→term-overlap) + **图谱(NetworkX→Neo4j)**，`ThreadPoolExecutor` 并行
- **RRF 融合 + Cross-Encoder 精排**：跨量纲倒数排名融合 → BGE 重排(缺失降级 embedding 余弦)
- **多轮 Standalone Query 改写**：复用千问把历史+提问重写为独立查询
- **多租户 + 细粒度权限**：`tenant_id` 逻辑隔离 + `allowed_users/owner_id` 软 ACL（未标记即公开，兼容旧数据）
- **双级缓存 + 限流**：Redis Query 缓存 + 热门 chunk LRU；按租户 QPS 限流(429)
- **可观测**：Prometheus 指标(`/metrics`) + 全链路 trace 落库(`rag_traces`) + 告警钩子
- **自适应 + 防幻觉**：动态 TopK + 失败回滚(K翻倍) + 低分拒答 + 强约束提示 + 事实校验
- **文档入库链路**：PDF/Word/MD/TXT/Excel 解析(+OCR) → 清洗 → 语义分块 → MD5 去重 → 版本管理 → 增量向量化
- **闭环评测**：RAGAS(缺失降级启发式)，输出 召回率/精准率/忠实度/幻觉率

### 新增 API（前缀 `/api/v1`，需 Bearer Token，租户用 `X-Tenant-Id` 头）
| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/rag/query` | 三路召回问答，返回带 `source_documents`(含 `sources:[vector/bm25/graph]`) |
| POST | `/rag/ingest` | 上传文档入库（解析/分块/去重/版本/向量化，可选建图谱） |
| GET | `/rag/eval` | 闭环评测报表 |
| GET | `/metrics` | Prometheus 指标 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/rag/query \
  -H "Authorization: Bearer demo-user-token" \
  -H "X-Tenant-Id: default" -H "Content-Type: application/json" \
  -d '{"question":"数字藏品的转赠规则是什么"}'
```

### 降级矩阵（无外部服务/未装依赖时自动回退，离线可跑）
| 组件 | 装了/起了就用 | 降级 |
| --- | --- | --- |
| 向量库 | Qdrant / Milvus / PGVector | InMemory 余弦 |
| 图谱 | Neo4j | NetworkX 内存图 → Null（停用） |
| BM25 | rank_bm25 | term-overlap(Jaccard) |
| 重排 | BGE Cross-Encoder | embedding 余弦 |
| 缓存 | Redis | 进程内内存(TTL/LRU) |
| 指标 | prometheus_client | no-op 占位 |
| 评测 | RAGAS | 启发式评测 |

### docker-compose 一键工业链路
`docker compose up` 会编排 **app + PostgreSQL + Qdrant + Redis + Prometheus(9090) + Grafana(3000) + Neo4j(可选)**；
app 默认 `RAG_VECTOR_BACKEND=qdrant`、`RAG_REDIS_URL`，自动走真实工业链路。

### RAG 子模块结构
```
app/rag/
├── retrieval/   # 三路召回：dense/bm25/graph + fusion(RRF)/rerank/query_rewrite/adaptive/pipeline
├── knowledge_graph/  # graph_store(NetworkX/Neo4j/Null) + extractor + index
├── ingestion/   # loaders/cleaner/chunker(语义分块)/pipeline
├── tenancy/     # 多租户 + 权限过滤
├── guardrails/  # prompts/refusal/faithfulness
├── observability/  # metrics/tracing/alerts
├── cache/       # 双级缓存
├── eval/        # RAGAS 评测
├── service.py   # RAGService 顶层编排
├── context.py / config.py / schemas.py / errors.py
└── qdrant_store.py / milvus_store.py / vector_store.py / embeddings.py / retriever.py
```

---

## 📄 演示账号

| 用户 | Token | 说明 |
| --- | --- | --- |
| demo | `demo-user-token` | 默认演示用户，持有部分藏品 |
| alice | `alice-token` | 备用用户 |
