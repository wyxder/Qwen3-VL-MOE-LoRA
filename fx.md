# Qwen3-VL-MoeLORA 项目全面分析与功能完善建议

> 分析日期：2026-12-12  
> 代码基线：`main@8ddfc5f` + 工作区未提交改动（`lora.py` 已补 target_modules 逗号、推理入口已改为自动解析 LoRA、`model_client.py` 已支持无 LoRA 回退）  
> 分析方式：静态代码审阅 + `python -m compileall -q .` + 目录/数据/日志核验；**本次没有运行模型推理**，因为当前工作区缺 `.venv`、基座权重与 checkpoint。  
> 结论口径：全文区分「已核验」「未实测」「历史数据」，不把 README 中的历史实验数字当作当前环境实测结果。

---

## 0. 结论摘要

| 维度 | 当前状态 | 评分 | 主要优势 | 主要短板 | 第一优先动作 |
| --- | --- | --- | --- | --- | --- |
| 前端 | 3 套 PyQt5 桌面界面 | B- | 图文聊天、图片预览、RAG 开关、生成参数、异步线程、归档 | 三套重复、无流式、无多轮、异常路径不完整 | 合并组件 + 流式输出 + 会话历史 |
| 后端 | 进程内多智能体编排 + 工具 | C+ | 5-Agent 串行、Reviewer 重写闭环、混合检索、依赖降级 | 无包结构、硬编码、无配置/日志/队列/HTTP API | 包化 + 配置化 + 错误/超时体系 |
| AI 服务 | 4 方案微调 + 本地推理 + 混合 RAG | B- | 单卡 8GB 可跑、方案横向对比、检索降级完整 | 当前无训练产物、无评测集、中文检索弱、自定义层版本风险 | 重跑训练 + 建评测集 + 统一 RAG |
| 整体 | 完整度较高的个人工程原型 | C+/B- | 数据→训练→推理→RAG→Agent→UI 闭环齐全，文档成套 | 当前不可开箱复现，评测与工程化缺位 | 先恢复“可运行”，再补“可评测” |

评分口径：A = 可交付；B = 可用但需补强；C = 原型可用；D = 当前不可运行。整体 `C+/B-` 表示“原型完成度高，但离可交付产品还有明显距离”。

三条核心判断：

1. **项目真正的价值在“链路完整 + 方案对比”**：四种 PEFT 方案、4-bit 量化、混合检索、5-Agent 编排和桌面端都在一个仓库里，适合作为工程能力展示与后续产品化的底座。
2. **当前最大的问题不是功能缺失，而是“不可复现”**：工作区没有基座权重、没有 `.venv`、`output/Qwen3-VL-4Blora` 为空，最近一次训练日志停在 42/310；根目录两套 UI 又无条件加载 LoRA，导致新环境无法直接启动。
3. **第二大的问题是“不可评测”**：没有单元测试、没有 RAG 评测集、没有生成质量指标；现有 loss/时长数据来自历史环境，不能直接作为当前代码质量的证据。

---

## 1. 项目定位与当前状态

### 1.1 项目是什么

一个面向单卡 8GB 显存的多模态大模型工程闭环：

- **基座**：Qwen3-VL-4B-Instruct（4,443,714,048 参数）
- **训练**：4-bit NF4 双量化 + LoRA / MoT-LoRA / MoE-LoRA / IA3 四种参数高效微调
- **数据**：COCO 2014 Caption → CSV → Qwen3-VL 对话 JSON
- **应用**：LangChain + FAISS + BM25 + Cross-Encoder 的本地 RAG，pyqt5 桌面端，5-Agent 编排（Planner / Manager / Knowledge / Responder / Reviewer）
- **形态**：**没有 HTTP/Web 后端**，对外提供的是 Python 模块 API、脚本入口和桌面 GUI

### 1.2 技术栈

| 层 | 组件 | 用途 | 现状 |
| --- | --- | --- | --- |
| 交互 | PyQt5 5.15.11 + QThread + QSS | 桌面窗口、聊天气泡、图片预览、异步推理 | 3 套界面 |
| 编排 | LangChain 1.4.7 / langchain-core / langchain-community | 文档加载、检索器、工具 | 已接入 |
| 检索 | FAISS + rank-bm25 + sentence-transformers | 向量召回、关键词召回、Cross-Encoder 精排 | 已接入，含降级 |
| 模型 | Transformers + PEFT + bitsandbytes + accelerate | 模型加载、4-bit 量化、LoRA 挂载、生成 | 已接入 |
| 训练 | datasets + Trainer + SwanLab | 数据映射、训练、可视化 | 4 个脚本 |
| 数据 | pandas + urllib + zipfile + huggingface_hub | COCO 下载、CSV/JSON 转换、基座下载 | 3 个脚本 |
| 工具 | LangChain `@tool` | 会话归档 `save_session_summary` | MCP 风格，非标准 MCP |

### 1.3 当前工作区快照

| 检查项 | 期望 | 本次实测 | 判定 |
| --- | --- | --- | --- |
| 代码语法 | 全部可编译 | `python -m compileall -q .` 退出码 0 | ✅ |
| Python 虚拟环境 | `.venv` 可用 | 工作区未发现 `.venv` | ❌ |
| 基座权重 | `qwen3-vl-4b-instruct/` 约 8.9GB | 目录不存在 | ❌ |
| 训练产物 | adapter / checkpoint 可加载 | `output/Qwen3-VL-4Blora/` 为空 | ❌ |
| 最近训练 | 310 步完成 | 日志最后可见 42/310，无完成标记；SwanLab 报 `swanboard` 缺失 | ⚠️ 中断 |
| 数据集 | 500 条样本 | `data_vl.json` 500；`data_vl_train.json` 496；`data_vl_test.json` 4 | ✅ |
| 图片 | 148 张不重复 COCO 图 | `coco_2014_caption/` 148 张 jpg | ✅ |
| 多智能体知识库 | 可检索文档 | `multi_agent/knowledge_base/sample.md` 1 个 | ⚠️ 仅示例 |
| 根 UI 知识库 | `rag_data/` | 不存在 | ❌ 检索为空 |
| 归档产物 | `multi_agent/output/reports/*.md` | 2 份历史归档 | ✅ |
| 依赖声明 | 全新环境一次安装可跑 | 缺 `modelscope`、`pandas`、`huggingface_hub`、`langchain-huggingface`；子模块写 `PySide6` 但源码用 `PyQt5` | ⚠️ |
| 测试 | `tests/` + pytest 配置 | 无 `tests/`、无 `conftest.py`、无 pytest 配置 | ❌ |
| 文档一致性 | 与当前代码同步 | README 仍称 `lora.py` 缺逗号、checkpoint 硬编码 | ⚠️ |
| 版本管理 | 代码/文档同步提交 | 有 7 个文件未提交修改，`qwen3-vl-4b-instruct/README.md` 显示删除 | ⚠️ |

> 结论：**代码层面是一个完整原型，但当前工作区不是“可运行状态”**。在没有基座、虚拟环境和 checkpoint 的情况下，`test.py`、`main_app_ui.py`、`main_langchain_ui.py` 都会在模型加载阶段失败；只有 `multi_agent/model_client.py` 在找不到 LoRA 时会回退基座，但基座目录同样缺失。

### 1.4 已核验 / 未实测 / 历史数据

| 类别 | 内容 | 证据 |
| --- | --- | --- |
| 已核验 | 全部 Python 文件语法可编译 | `compileall` 退出码 0 |
| 已核验 | 数据规模、图片数量、归档数量、目录现状 | 本次目录扫描与 JSON 统计 |
| 已核验 | 最近训练中断（42/310），`output` 为空 | `lora_train_2026-12-10.log` 与目录检查 |
| 已核验 | 依赖声明与源码导入不一致 | requirements 与顶层 import 对照 |
| 未实测 | UI 实际启动、模型推理、PEFT 自定义层、RAG 检索效果、训练复现 | 缺 `.venv`、基座、checkpoint |
| 历史数据 | 四方案平均 loss / 训练时长 / 吞吐、310 步训练、checkpoint-310 | README、README1、`doc/解决.md` 及历史训练记录；**不是本机当前实测** |

> 这条边界很重要：下文所有“历史结果”只用于方案参考，不能作为当前代码质量或当前环境的验收依据。

### 1.5 模块成熟度评分

| 模块 | 完成度 | 可用性 | 主要风险 | 评级 |
| --- | --- | --- | --- | --- |
| 数据流水线 | 90% | 需网络下载 | CSV 存绝对路径、下载无校验、无断点续传 | B |
| 训练脚本 | 80% | 需 GPU + 基座 | 硬编码、四份重复、自定义层版本敏感 | B- |
| 推理封装 | 80% | 需基座 + 权重 | 根 UI 无 fallback、无流式、无超时 | B- |
| RAG | 75% | 需首次下载模型 | 中文 embedding 弱、融合打分简化、无评测 | C+ |
| 5-Agent 编排 | 75% | 可用 | 串行延迟、Manager 不真正路由、Reviewer 解析脆弱 | C+ |
| 桌面 UI | 80% | 可用 | 三套重复、无多轮/流式、异常路径 | B- |
| 工程化 | 40% | — | 无测试/配置/日志/API/CI | D+ |
| 文档 | 80% | — | 内容成套但与代码漂移 | B- |

---

## 2. 架构总览

### 2.1 分层架构

```mermaid
flowchart TB
    UI[PyQt5 桌面端<br/>3 套入口] --> ORCH[MultiAgentOrchestrator<br/>5-Agent 串行编排]
    UI --> RAG_ROOT[根 UI 自带 RAG<br/>FAISS / LCEL]
    ORCH --> RAG[HybridRetriever<br/>BM25 + FAISS + Rerank]
    ORCH --> LLM[LocalMultimodalModel<br/>Qwen3-VL-4B 4bit + LoRA]
    ORCH --> TOOL[save_session_summary<br/>Markdown 归档]
    RAG_ROOT --> LLM
    DATA[COCO 数据流水线] --> TRAIN[LoRA / MoT / MoE / IA3<br/>trainer + SwanLab]
    TRAIN --> LLM
    KB[knowledge_base / rag_data] --> RAG
```

| 层 | 主要文件 | 职责 |
| --- | --- | --- |
| 交互层 | `main_app_ui.py`、`main_langchain_ui.py`、`multi_agent/main_app.py` | 聊天、图片、参数、计划/证据展示 |
| 编排层 | `multi_agent/multi_agent.py` | Agent 角色定义与串行流程 |
| 检索层 | `multi_agent/rag_pipeline.py` | 文档加载、分块、混合召回、重排 |
| 模型层 | `multi_agent/model_client.py`、`langchain_wrappers.py` | 单例加载、4-bit、图文生成 |
| 工具层 | `multi_agent/tools.py` | 会话归档 |
| 训练层 | `lora.py`、`MotLoRA.py`、`MoeLORA.py`、`AdapterTuning.py` | 四种 PEFT 方案训练与验证 |
| 数据层 | `download_model.py`、`download_data2csv.py`、`csv2json.py` | 基座下载、COCO 下载、JSON 转换 |

### 2.2 三条运行链路

| 链路 | 入口 | 检索方式 | 模型 | 适用场景 |
| --- | --- | --- | --- | --- |
| 纯 FAISS 版 | `python main_app_ui.py` | 全文档向量（不分块），仅 `.txt` | 基座 + LoRA | 快速验证 RAG |
| LangChain 链式版 | `python main_langchain_ui.py` | `DirectoryLoader` + 500/50 分块 + FAISS | 基座 + LoRA | 演示 LCEL |
| 5-Agent 版 | `cd multi_agent && python main_app.py` | 600/80 分块 + BM25/FAISS + 精排 | 基座 + 可选 LoRA | 完整多智能体体验 |

三条链路的检索实现、分块参数、知识库目录、embedding 模型和 UI 组件都不完全一致，这是后续维护成本的主要来源之一。

### 2.3 关键设计取舍

| 设计 | 优点 | 代价 | 建议 |
| --- | --- | --- | --- |
| 全本地化，无云 API | 数据不出内网，隐私友好 | 首次下载大、冷启动慢 | 保留；补充离线安装包与缓存 |
| 4-bit NF4 量化 | 8GB 可跑 4B 模型 | 精度损失、部分算子兼容性 | 保留；锁定 bitsandbytes/transformers 版本 |
| 模型单例 | 避免重复占显存 | 单进程只能串行推理 | 保留；服务化时加请求队列 |
| 5-Agent 串行 | 过程可解释、易拆解 | 4–6 次生成，延迟高 | 改为意图路由 + 预算控制 |
| 混合检索 | 兼顾语义与关键词 | 参数经验化、无评测 | 建评测集后调参，改用 RRF |
| 关键词触发归档 | 实现简单 | 容易误触发 | 改为显式命令/按钮 |

---

## 3. 前端分析（PyQt5 桌面端）

### 3.1 已有功能

| 功能 | 实现位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| 聊天窗口与气泡 | `main_app.py:102-312`、`main_app_ui.py:331-736`、`main_langchain_ui.py:350-596` | ✅ | 三套独立实现 |
| 图片选择 / 预览 | 三个 UI 均有 `QFileDialog` + 大图预览 | ✅ | 仅单张 |
| RAG 开关 | `main_app.py:207-209`、`main_app_ui.py:578-581` | ✅ | 根 UI 与 5-Agent 均有 |
| 生成参数 | `main_app_ui.py:583-602` | ✅ | 最大长度 / temperature |
| 计划与检索侧栏 | `main_app.py:191-210` | ✅ | 仅 5-Agent |
| 异步推理 | `QThread` + `finished` 信号 | ✅ | 不阻塞 UI |
| 会话归档 | `tools.py:24-37` | ✅ | 关键词触发，写 Markdown |
| 状态栏 / 主题样式 | QSS 内联 | ✅ | 三套风格不统一 |
| 流式输出 | 无 | ❌ | 一次性等待完整回答 |
| 多轮上下文 | 仅 UI 保存历史 | ⚠️ | 普通轮次不传给模型 |
| Markdown 渲染 | 无 | ❌ | 表格/代码/列表显示为纯文本 |
| 会话管理 | 无 | ❌ | 无新建/清空/重命名/导出按钮 |
| 知识库管理 | 无 | ❌ | 只能手工放文件 |

### 3.2 问题与完善建议

| ID | 优先级 | 位置 | 问题 | 建议 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| F1 | P0 | `main_app_ui.py:227-242` | `Worker.run` 没有 `try/except`，生成异常时 `finished` 不发射，发送按钮永久禁用 | 增加 `failed` 信号 + `try/except`；异常时弹窗并恢复按钮 | 模拟模型异常，按钮 1 秒内恢复可发送 |
| F2 | P0 | `main_app_ui.py:67`、`main_langchain_ui.py:73` | 无条件 `PeftModel.from_pretrained`，无 checkpoint 直接崩溃 | 复用 `model_client._resolve_lora_checkpoint` 的 fallback 逻辑；找不到 LoRA 时加载基座并提示 | 删除 `output` 后仍能以基座模式启动 |
| F3 | P1 | 三套 UI 全部 | `ChatBubble`、`ChatArea`、`MainWindow` 大量重复 | 抽 `ui/widgets.py`、`ui/theme.py`、`ui/main_window.py`，三入口共用 | 新增一个 UI 入口不再复制 300+ 行 |
| F4 | P1 | `main_app_ui.py:170-210`、`multi_agent.py:162-256` | 普通问答不传历史，追问“它呢”无法指代 | 增加 `SessionStore`，发送最近 N 轮 + 长对话摘要 | 第二轮追问能正确指代上一轮主题 |
| F5 | P1 | 三套 UI | 无流式、无取消；4B 模型串行 4 次生成，等待时间长 | `TextIteratorStreamer` + `token` 信号；提供“停止生成” | 首 token 可见；点击停止后 2 秒内结束 |
| F6 | P1 | `main_app_ui.py:275-278` | `QLabel` + QSS `line-height` 在 Qt 中不生效，长文本/表格显示差 | 改用 `QTextBrowser` + Markdown 渲染，保留复制能力 | 表格、代码块、引用可读 |
| F7 | P2 | 三套 UI | 无会话管理；归档靠关键词，`summary` 子串会误触发 | 增加“新建/清空/导出”按钮；归档改为显式命令 | 普通英文提问含 summary 不会生成归档 |
| F8 | P2 | `main_app_ui.py:90-91` | 根 UI 只读 `.txt`，与 5-Agent 的 md/pdf/csv/log 支持不一致 | 统一文档加载器，支持 `.md/.pdf/.csv/.log` | 同一个 md 文件在三套 UI 均可检索 |
| F9 | P2 | `model_client.py:36-37` | 默认总是加载 LoRA，用户无法选择基座/MoE/IA3 | 设置页增加 adapter 选择；显示当前 adapter 与路径 | 切换 adapter 后状态栏显示正确 |
| F10 | P2 | 三套 UI | 无 `closeEvent`；生成中关闭窗口可能触发 QThread 销毁崩溃 | 关闭时取消生成并 `wait()`；清理 worker | 生成中关窗无崩溃、无残留线程 |
| F11 | P3 | 全局 | 品牌/图标不一致：`小苔藓` vs `xiao taixian`；`image/logo.png` 不存在，`multi_agent/logo.png` 存在 | 统一产品名、图标路径、字体与 QSS 变量 | 三端标题/图标/配色一致 |

### 3.3 前端目标结构

```text
app/
├── ui/
│   ├── main_window.py      # 共用主窗口
│   ├── widgets.py          # ChatBubble / ChatArea / 参数面板
│   └── theme.py            # QSS 变量、字体、圆角、颜色
├── services/
│   ├── chat_service.py     # 流式对话、取消、历史注入
│   ├── model_service.py    # 模型/adapter 选择
│   └── rag_service.py      # 索引构建/重建
└── state/
    └── session_store.py    # SQLite/JSONL 会话持久化
```

关键接口建议：

```python
class ChatService:
    def stream(self, session_id: str, question: str, image_paths: list[str]) -> Iterator[StreamEvent]:
        """按 token 产出事件，支持 cancel()。"""
```

前端不必引入额外 UI 框架。现有的 QSS 已经够用，建议把颜色、字号、圆角集中为 QSS 变量，减少三套界面之间的视觉漂移；同时去掉不必要的阴影和装饰，保持简洁。

### 3.4 前端验收清单

| # | 场景 | 通过标准 |
| --- | --- | --- |
| 1 | 无 LoRA 启动根 UI | 提示“未找到 LoRA，使用基座”，窗口正常 |
| 2 | 有 LoRA 启动 | 状态栏显示 adapter 路径 |
| 3 | 上传图片提问 | 回答包含图片内容 |
| 4 | 流式输出 | 首 token 可见，生成中可停止 |
| 5 | 多轮追问 | 能指代上一轮对象 |
| 6 | 模型异常 | 弹窗提示，按钮恢复 |
| 7 | 生成中关闭窗口 | 无崩溃、无残留线程 |
| 8 | 长文本/表格回答 | 可滚动、可复制、排版正常 |

---

## 4. 后端分析（工程编排 / 服务层）

### 4.1 定位说明

项目 README 明确写着“**没有 HTTP / Web 后端**”。因此这里的“后端”指：

- Python 进程内的多智能体编排层
- 模型单例与推理封装
- RAG 检索管线
- 工具调用与归档
- 配置、日志、异常、会话等工程支撑

这不是缺陷，而是产品形态选择：作为桌面工具/个人项目，无 HTTP 是合理的；如果要多人使用、远程访问或 Web 化，再引入服务层。

### 4.2 已有能力

| 能力 | 实现位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| 5-Agent 串行编排 | `multi_agent.py:138-256` | ✅ | Planner → Knowledge → Manager → Responder → Reviewer |
| Reviewer 重写闭环 | `multi_agent.py:198-208` | ✅ | 最多重写 1 次 |
| 模型单例 | `model_client.py:51-57` | ✅ | 线程安全双检锁 |
| LoRA 自动解析 | `model_client.py:69-78` | ✅ | 最终 adapter / 最新 checkpoint |
| 无 LoRA 回退 | `model_client.py:100-105` | ✅ | 仅 5-Agent 路径具备 |
| 混合检索 | `rag_pipeline.py:137-264` | ✅ | BM25 + FAISS + Cross-Encoder |
| 依赖降级 | `rag_pipeline.py:27-41` | ✅ | 缺 BM25 / reranker 时降级 |
| 会话归档 | `tools.py:24-37` | ✅ | LangChain `@tool` |
| 配置管理 | 无 | ❌ | 路径/模型/参数全部硬编码 |
| 日志与追踪 | 仅 `print` | ❌ | 无结构化日志、无耗时统计 |
| 会话持久化 | 仅内存列表 | ❌ | 重启丢失 |
| HTTP API / 队列 | 无 | ❌ | 单进程串行 |

### 4.3 问题与完善建议

| ID | 优先级 | 位置 | 问题 | 建议 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| B1 | P0 | `multi_agent/main_app.py:9` | `multi_agent/` 没有 `__init__.py`，`from multi_agent import ...` 依赖“当前目录 + 同名文件”碰巧成立 | 增加 `__init__.py`，改为包内相对导入；支持 `python -m multi_agent.main_app` | 根目录与子目录均可启动 |
| B2 | P1 | 全项目 | 模型路径、知识库路径、top_k、权重、adapter 全部硬编码 | 引入 `config.yaml` + pydantic-settings；环境变量可覆盖 | 不改代码即可切换 adapter/知识库/模型 |
| B3 | P1 | `multi_agent/main_app.py:303-308` | 模型或索引加载失败时直接崩溃，无用户可读提示 | 统一异常类型 `ModelLoadError` / `RagError` / `GenerationError`；启动前预检 | 缺 checkpoint 时提示并回退基座 |
| B4 | P1 | `multi_agent.py:162-256` | 串行 4–6 次生成，无总超时、无 token 预算、无取消 | 每阶段设置 `max_new_tokens`、`timeout`、总预算；超时降级返回部分结果 | 超时请求 30 秒内返回并标注“未完成” |
| B5 | P1 | `multi_agent/main_app.py:108` | 对话历史只在内存，关闭即丢 | SQLite 或 JSONL 会话存储；按 `session_id` 读写 | 重启后恢复最近会话 |
| B6 | P1 | 全项目 | 只有 `print`，无法定位一次请求的各阶段耗时 | `logging` + JSON 格式 + `request_id` + stage timing + token 统计 | 一次请求能输出各阶段耗时 |
| B7 | P2 | 全项目 | 无 HTTP API，无法被 Web/IDE/其他服务调用 | 可选 FastAPI：`/chat`、`/chat/stream`、`/rag/reindex`、`/sessions`、`/health` | `curl` 可完成一次问答，OpenAPI 可访问 |
| B8 | P2 | 模型层 | 单 GPU 无并发队列；多请求会竞争显存 | 单 worker 队列 + 背压 + 429；请求排队可见 | 5 个并发请求不 OOM，排队状态可查 |
| B9 | P2 | `multi_agent.py:258-267` | 归档关键词用子串匹配，`summary` 会误触发 | 改为显式命令/按钮；工具返回结构化结果 | 普通提问含 summary 不归档 |
| B10 | P2 | 全项目 | 无测试、无 CI、无锁依赖 | 建立 pytest + lock 文件；CI 跑语法/单测 | PR 必须通过测试 |

### 4.4 可选服务化 API 草案

如果后续需要 Web 化或对外集成，建议的最小 API：

| 方法 | 路径 | 入参 | 出参 | 说明 |
| --- | --- | --- | --- | --- |
| POST | `/api/chat` | `{session_id, question, image_paths?, use_rag?}` | `{answer, plan, docs, summary_path?}` | 同步问答 |
| POST | `/api/chat/stream` | 同上 | SSE：`token` / `plan` / `docs` / `done` / `error` | 流式问答 |
| POST | `/api/rag/reindex` | `{knowledge_dir?}` | `{docs, chunks, elapsed}` | 重建索引 |
| GET | `/api/sessions` | — | `[{id, title, updated_at}]` | 会话列表 |
| GET | `/api/sessions/{id}` | — | `{messages, plans, docs}` | 会话详情 |
| GET | `/health` | — | `{model, adapter, device, vram, index}` | 健康检查 |
| POST | `/api/feedback` | `{request_id, rating, comment}` | `{ok}` | 反馈采集，用于评测 |

服务化时需要注意：GPU 推理必须串行排队；上传图片要限制大小与类型；本地路径不要直接暴露给远程调用方。

### 4.5 后端验收清单

| # | 场景 | 通过标准 |
| --- | --- | --- |
| 1 | 从根目录启动 5-Agent | `python -m multi_agent.main_app` 可用 |
| 2 | 缺 checkpoint | 自动回退基座并提示 |
| 3 | 缺知识库 | 检索为空但不崩溃 |
| 4 | 模型生成异常 | 返回结构化错误，UI 可恢复 |
| 5 | 会话持久化 | 重启后历史仍在 |
| 6 | 请求超时 | 按预算中止并标注 |
| 7 | 结构化日志 | 每次请求有 `request_id` 与阶段耗时 |
| 8 | 可选 API | `/health` 与 `/chat` 可调通 |

---

## 5. AI 服务分析

### 5.1 微调训练

#### 现状

| 方案 | 脚本 | 可训练参数 | 目标模块 | 当前工作区产物 | 历史结果（非当前实测） | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA | `lora.py` | 5,898,240（≈0.133%） | 文本 q/k/v/o + 视觉 q/k，共 6 类 | `output/Qwen3-VL-4Blora/` 为空 | 平均 loss 1.5232；约 94.4 min；0.438 samples/s | 工作区已补逗号、`save_model`、自动 checkpoint |
| MoT-LoRA | `MotLoRA.py` | 未在当前代码中打印 | 同上 6 类 | 无 | 未单独留存 loss 日志 | 自定义 `MotLoraLayer`，含 Conv1d token 混合 |
| MoE-LoRA | `MoeLORA.py` | 10,298,240（≈0.245%） | 同上 6 类 | 无 | 平均 loss 1.4217；约 130.1 min；0.318 samples/s | 自定义 `MOELoraLayer`，2 专家 + Top-1 门控 |
| IA3 Adapter | `AdapterTuning.py` | 7,340,928（≈0.165%） | 文本与视觉各 7 类，共 14 类 | 无 | 平均 loss 1.9296；约 89.1 min；0.464 samples/s | 官方 IA3，风险最低 |
| 训练日志 | `lora_train_2026-12-10.log` | — | — | — | 最后可见 42/310，无完成标记 | 判断为中断 |

#### 问题与建议

| ID | 优先级 | 位置 | 问题 | 建议 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T1 | P0 | `output/` | 当前无任何 adapter/checkpoint，训练日志中断 | 在目标环境重跑 LoRA（可先 1 epoch 验证链路），统一保存 `adapter_config.json` + `adapter_model.safetensors` + `metrics.json` | `output/Qwen3-VL-4Blora` 可被 `test.py` 直接加载 |
| T2 | P0 | `MoeLORA.py:192-238`、`:296-315` | 自定义层与 PEFT 版本强耦合：`_create_lora_expert` 使用 `self.r`（PEFT `LoraLayer` 中通常是按 adapter 名索引的 dict）；验证配置未设置 `adapter_layer`，加载时可能回退标准 LoRA 层导致键不匹配 | 在目标 PEFT 版本跑“2 步训练 → 保存 → 重载 → 推理”smoke；必要时改用官方多 adapter 组合或注册自定义模块；锁定 peft 版本 | MoE 训练/保存/重载/推理全链路通过 |
| T3 | P0 | `MotLoRA.py:375-398` | 验证配置同样未绑定 `adapter_layer`；自定义层绕过 PEFT 的 `lora_A/lora_B`，保存/加载命名可能不一致 | 与 T2 同一套 smoke；明确 `MotLoraLayer` 与 PEFT 权重命名的映射 | MoT 训练/保存/重载/推理全链路通过 |
| T4 | P0 | 四个训练脚本 | 训练脚本 90% 重复，路径/超参/数据切分全部硬编码 | 抽 `training/data.py`、`training/peft_factory.py`、`training/train.py`；用 `--method` 与 `config.yaml` 驱动 | 新增一种 PEFT 方案只需新增配置/少量代码 |
| T5 | P1 | `lora.py:137-138` | 固定“末 4 条”为测试集，样本极少；同一 `image_id` 可能跨集 | 按 `image_id` 分组切分，固定 seed，验证集至少 50 条；报告 train/val/test 统计 | 切分可复现，同图不跨集 |
| T6 | P1 | 四个训练脚本 | 无随机种子、无 `eval_strategy`、无早停/最佳 checkpoint 选择 | 增加 `seed`、`data_seed`、`eval_steps`、`load_best_model_at_end`、`EarlyStoppingCallback` | 报告含 seed 与验证曲线 |
| T7 | P1 | `process_func` 全部脚本 | 任务定义与产品目标错位：训练数据是英文 COCO caption + “COCO Yes:”，桌面助手是中文问答 | 明确“微调是实验，不是产品能力”：桌面默认基座可做 A/B；或构建中文图文指令数据再微调 | 50 条中文问答上，微调后不弱于基座 |
| T8 | P1 | 四个训练脚本 | 图像固定 280×280，细节损失明显 | 增加 448/560 分辨率实验；配合梯度累积/分辨率分组控制显存 | 8GB 不 OOM，质量指标有提升 |
| T9 | P2 | `lora.py:119-120` 等 | `model_id` 用本地路径，tokenizer/processor 用相对名，易触发 HF 仓库校验 | 统一用 `Path(__file__).parent / "qwen3-vl-4b-instruct"`，设置 `local_files_only=True` | 任意 cwd 可运行 |
| T10 | P2 | 四个训练脚本 | 只有 `lora.py` 调用了 `trainer.save_model`；其他脚本只留 checkpoint | 统一保存最终 adapter + `run_manifest.json`（git commit、数据 hash、超参、环境版本） | 每个 output 目录可直接被推理加载 |
| T11 | P2 | SwanLab 回调 | 本地 dashboard 报 `Please install swanboard` | 安装 `swanlab[dashboard]` 或明确离线模式；日志保留路径 | 训练启动无红色错误 |
| T12 | P2 | requirements | 缺少 `modelscope`、`pandas`、`huggingface_hub`、`langchain-huggingface`；子模块声明 `PySide6` | 拆分 `requirements-base/train/rag/ui/dev` 并生成 lock | 全新 venv 一次安装可跑 |

> 训练侧最关键的一句话：**先证明“当前代码能训练、能保存、能重载”，再谈 loss 对比**。当前 README 的历史 loss 不能替代本机复现。

### 5.2 推理服务

#### 现状

| 能力 | 实现位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| 4-bit NF4 双量化 | `model_client.py:80-108` | ✅ | 有 CUDA 时启用 |
| 模型单例 | `model_client.py:51-57` | ✅ | 避免重复占显存 |
| LoRA 自动解析 | `model_client.py:69-78` | ✅ | 最终 adapter / 最新 checkpoint |
| 图文输入 | `model_client.py:122-186` | ✅ | 本地路径 / URL |
| 生成参数 | `generate(max_new_tokens, temperature)` | ✅ | 可调 |
| 流式输出 | 无 | ❌ | 一次性返回 |
| 取消/超时 | 无 | ❌ | 只能等待 |
| 请求缓存 | 无 | ❌ | 重复问题重复计算 |
| adapter 切换 | 无 | ❌ | 默认固定 LoRA |
| 图片压缩/EXIF 处理 | 无 | ❌ | 直接 `Image.open(...).convert("RGB")` |
| 健康检查/VRAM 指标 | 无 | ❌ | 无法判断服务状态 |

#### 问题与建议

| ID | 优先级 | 建议 | 验收标准 |
| --- | --- | --- | --- |
| I1 | P0 | 统一“无 LoRA 回退基座”到三个入口；根 UI 不要再无条件 `PeftModel.from_pretrained` | 删除 `output` 后 `test.py`/两套 UI 均能基座启动 |
| I2 | P1 | 增加 adapter 选择与任务路由：COCO caption 适配器用于描述任务，通用问答默认基座 | UI 显示当前 adapter；A/B 可切换 |
| I3 | P1 | 用 `TextIteratorStreamer` 实现流式；提供 `stop()` | 首 token 可见，停止后 2 秒内结束 |
| I4 | P1 | 检查 4-bit + `device_map="auto"` 后再 `.to(device)` 的兼容性（`model_client.py:106`、`main_app_ui.py:68`） | 目标版本无警告/报错；或移除重复 `.to()` |
| I5 | P1 | 图片预处理加限制：最大边长、总像素、文件大小、EXIF 旋转修正 | 50MB 图片不 OOM，方向正确 |
| I6 | P1 | 统一 prompt 模板，版本化管理（`prompts/chat_v1.md` 等） | 三端同一问题输出风格一致 |
| I7 | P2 | 增加 LRU 缓存（问题 + 图片 hash + adapter + 参数） | 重复问题命中缓存 < 100ms |
| I8 | P2 | 增加 `/health`：device、VRAM、adapter、index、模型版本 | 服务状态可查 |

### 5.3 RAG

#### 现状

| 能力 | 实现位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| 多编码文本加载 | `rag_pipeline.py:64-80` | ✅ | utf-8/utf-16/gbk/gb2312/latin-1 + 兜底 |
| 多格式支持 | `rag_pipeline.py:54-56` | ✅ | txt/md/mdx/csv/log/pdf |
| 递归分块 | `rag_pipeline.py:219` | ✅ | 600 / 80 |
| FAISS 向量召回 | `rag_pipeline.py:224-225` | ✅ | Top-8 |
| BM25 关键词召回 | `rag_pipeline.py:227-238` | ✅ | Top-8，缺失自动降级 |
| Cross-Encoder 精排 | `rag_pipeline.py:241-257` | ✅ | bge-reranker-base，Top-4 |
| 混合打分 | `rag_pipeline.py:156-197` | ⚠️ | 用 `weight/(idx+1)` 近似排名融合，未使用原始分数 |
| 索引持久化 | 无 | ❌ | 每次启动重建 |
| 热更新/增量 | 无 | ❌ | 新增文档需重启 |
| 检索评测 | 无 | ❌ | 无 Recall@K / MRR / nDCG |
| 中文 embedding | `all-MiniLM-L6-v2` | ⚠️ | 英文为主，中文语义弱 |
| 中文 BM25 分词 | 默认空格切分 | ⚠️ | 中文整句易被当作单一 token |
| 引用页码/偏移 | 无 | ❌ | 只显示 source |

#### 问题与建议

| ID | 优先级 | 位置 | 问题 | 建议 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| R1 | P1 | `rag_pipeline.py:156-197` | 融合打分只看名次，BM25/FAISS 原始分数未参与；同一文档在两路命中取 max 而非融合 | 改用 RRF（Reciprocal Rank Fusion）或 min-max 归一化分数融合；权重可配置 | 50 QA 上 Recall@5 不低于基线并记录 |
| R2 | P1 | `rag_pipeline.py:45` | `all-MiniLM-L6-v2` 中文能力弱 | 换 `BAAI/bge-m3`、`bge-small-zh-v1.5` 或 multilingual-e5；先做离线对比 | 中文 QA Recall@5 有可量化提升 |
| R3 | P1 | `rag_pipeline.py:231` | BM25 默认按空格切分，中文效果差 | 自定义 `preprocess_func`（jieba 分词）或使用支持中文的 BM25 | 中文专名/编号问题命中率提升 |
| R4 | P1 | — | 无检索评测集 | 建 30–50 条 `(question, gold_doc/chunk)`，报告 Recall@K、MRR、nDCG | 评测脚本可重复运行 |
| R5 | P1 | `rag_pipeline.py:203-264` | 每次启动重建 FAISS，无缓存/增量 | `FAISS.save_local/load_local` + 文档 hash manifest；提供重建命令 | 二次启动加载索引 < 2s |
| R6 | P1 | 三套 UI | 三套 RAG 实现不一致：根 UI 不分块且只 txt；5-Agent 600/80；LangChain 500/50 | 抽统一 `rag/` 包，三端复用 | 同库同问题 Top-3 一致 |
| R7 | P2 | `rag_pipeline.py:82-84` | PDF 只提取文本，扫描件/表格无效；无页码引用 | 可选接入 OCR/PyMuPDF；chunk metadata 记录 page/offset | 扫描 PDF 可检索；引用可定位页码 |
| R8 | P2 | `knowledge_base/sample.md` | 示例知识库与归档样例包含个人保送信息，公开仓库有隐私风险 | 脱敏为通用示例；增加文档元数据与权限标签 | 仓库中无个人敏感信息 |
| R9 | P2 | `rag_pipeline.py:241-257` | reranker 首次下载约 1GB，启动阻塞 | 缓存模型、离线安装包；提供轻量 reranker 选项 | 离线环境可启动 |
| R10 | P2 | `rag_pipeline.py:27-41` | 降级路径存在但无测试 | 用 monkeypatch 模拟缺 BM25/缺 reranker/空知识库 | 3 条降级路径均有测试 |

### 5.4 多智能体编排

#### 现状

| Agent | 职责 | 实现位置 | 现状 |
| --- | --- | --- | --- |
| Planner | 拆解 3–5 个步骤 | `multi_agent.py:33-43` | ✅ 文本计划 |
| Knowledge | 检索知识库 | `multi_agent.py:47-63` | ✅ Top-3/4 |
| Manager | 判断是否用知识库、给额外提示 | `multi_agent.py:67-80` | ⚠️ 只产出文本，不驱动路由 |
| Responder | 综合计划/上下文/图片生成答案 | `multi_agent.py:84-112` | ✅ 支持 Reviewer 反馈重写 |
| Reviewer | PASS/RETRY 质检 | `multi_agent.py:115-135` | ⚠️ 字符串解析，格式不稳健 |
| Orchestrator | 串行协作与归档 | `multi_agent.py:138-256` | ✅ 最多 1 次重写 |
| Tool | 会话归档 | `tools.py:24-37` | ✅ 关键词触发 |

#### 问题与建议

| ID | 优先级 | 位置 | 问题 | 建议 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| A1 | P1 | `multi_agent.py:181-190` | Manager 的建议只拼进 `plan`，实际是否检索由 `use_knowledge` 决定 | Manager 输出结构化 JSON `{use_kb, need_rewrite, tools}` 并驱动分支 | 简单问题跳过检索；知识问题必检索 |
| A2 | P1 | `multi_agent.py:128-135` | Reviewer 依赖“包含 verdict 的英文行”，中文/格式偏移会误判为 RETRY | 改用 JSON 输出 + schema 校验；解析失败按“低置信度”处理并记录 | 异常输出不会误判 PASS/RETRY |
| A3 | P1 | `multi_agent.py:162-256` | 每次问答固定 4 次生成，RETRY 时最多 6 次；无预算控制 | 意图路由：简单问答 1 次生成；Planner 与 Knowledge 并行；只在低置信度时 Reviewer | 简单问题 P95 延迟明显下降 |
| A4 | P1 | `multi_agent.py:192-208` | 无总超时/取消；长回答可能拖住 UI | 每阶段 `max_new_tokens` + `timeout` + 总预算；超时返回部分结果 | 超时请求按预算返回并标注 |
| A5 | P1 | `multi_agent.py:162-256` | 普通轮次不注入 `chat_history`，多轮能力缺失 | 增加 conversation state；最近 N 轮 + 摘要记忆 | 追问指代正确 |
| A6 | P2 | `multi_agent.py:258-267` | `summary` 子串误触发归档 | 显式命令/按钮；关键词只作为兜底 | 普通提问不归档 |
| A7 | P2 | `tools.py` | “MCP 风格”不是标准 MCP：没有 JSON-RPC/资源/提示协议 | 要么改名为“本地工具”，要么实现标准 MCP Server（stdio） | MCP 客户端可列出并调用工具 |
| A8 | P2 | `multi_agent.py` | 无结构化 trace，UI 只能看到最终 plan 文本 | 输出 stage events（阶段、耗时、token、命中文档） | UI 显示时间线 |

### 5.5 AI 服务质量评估方案

| 评估对象 | 指标 | 方法 | 频率 |
| --- | --- | --- | --- |
| 微调 | 验证 loss、BLEU/ROUGE/CIDEr、人工抽样 | 固定验证集 + 生成脚本 | 每次训练 |
| 图文问答 | 事实一致性、完整性、引用准确率 | 50 条人工评分 + LLM-as-a-Judge | 每次模型/adapter 变更 |
| RAG | Recall@K、MRR、nDCG、引用命中 | 30–50 条标注 QA | 每次检索参数/模型变更 |
| Agent | 任务完成率、平均生成次数、P95 延迟 | trace 统计 | 每周 |
| 前端 | 首 token、完整回答时间、异常恢复率 | UI 埋点/日志 | 每次发布 |

---

## 6. 关键缺陷与优先级总表

### P0：不修就无法稳定运行

| ID | 位置 | 问题 | 动作 | 验收 |
| --- | --- | --- | --- | --- |
| P0-1 | 工作区 | 缺基座、`.venv`、checkpoint、`rag_data` | 下载基座、重建 venv、跑 LoRA 或启用基座 fallback、创建知识库 | 至少基座模式可启动 |
| P0-2 | `MoeLORA.py:192-238`、`MotLoRA.py:221-287` | 自定义 PEFT 层版本敏感，保存/重载可能键不匹配 | 目标版本 2 步 smoke + 保存/重载/推理；必要时改官方多 adapter | 两种方案全链路通过 |
| P0-3 | `multi_agent/main_app.py:9` | 无 `__init__.py`，导入依赖 cwd/同名文件 | 包化 + 相对导入 + `python -m` | 根目录/子目录均可启动 |
| P0-4 | `requirements.txt`、`multi_agent/requirements.txt` | 依赖缺失/错误（modelscope、pandas、huggingface_hub、langchain-huggingface、PySide6） | 拆分依赖 + lock 文件 | 全新 venv 一次安装 |
| P0-5 | `main_app_ui.py:67`、`main_langchain_ui.py:73` | 无 checkpoint 直接崩溃；`Worker.run` 异常卡死 | fallback 基座 + `failed` 信号 + 异常恢复 | 无权重可启动；异常可恢复 |

### P1：直接影响体验与可信度

| ID | 位置 | 问题 | 动作 | 验收 |
| --- | --- | --- | --- | --- |
| P1-1 | 三套 UI | 无多轮历史 | SessionStore + 最近 N 轮 + 摘要 | 追问指代正确 |
| P1-2 | 三套 UI | 无流式/取消/超时 | Streamer + token 信号 + stop | 首 token 可见、可停止 |
| P1-3 | 训练脚本 | 数据切分过简、无验证集/指标 | 按 image_id 分组 + val≥50 + 自动指标 | 训练报告可复现 |
| P1-4 | 训练/推理 | 英文 COCO 微调 vs 中文问答产品目标错位 | 基座 A/B 或中文指令数据 | 中文问答不弱于基座 |
| P1-5 | `rag_pipeline.py` | 融合打分简化、中文 embedding/分词弱 | RRF + bge-m3 + jieba | Recall@5 可量化提升 |
| P1-6 | `rag_pipeline.py` | 索引不持久化/不热更新 | save_local/load_local + hash + reindex | 二次启动 < 2s |
| P1-7 | 三套 UI/RAG | 实现不一致 | 抽公共包 | 同库同问题 Top-3 一致 |
| P1-8 | README/start.md | 文档与代码漂移 | 单一事实源 + 命令校验 | 文档命令可复制执行 |
| P1-9 | `sample.md`/报告 | 个人信息与归档误触发 | 脱敏 + 显式归档命令 | 仓库无敏感信息；普通提问不归档 |

### P2/P3：工程化与扩展

| 优先级 | 事项 | 建议 |
| --- | --- | --- |
| P2 | 配置化 | `config.yaml` + pydantic-settings + 环境变量 |
| P2 | 日志/trace | `logging` + JSON + request_id + stage timing |
| P2 | 知识库管理 UI | 添加/删除/重建索引/查看命中 |
| P2 | adapter 选择 | 基座/LoRA/MoE/IA3 切换与显示 |
| P2 | Markdown 渲染 | `QTextBrowser` + 代码块/表格/引用 |
| P2 | 会话管理 | 新建/清空/重命名/导出 |
| P2 | 测试覆盖 | pytest 单测 + pytest-qt smoke + mock 集成 |
| P2 | 可选 FastAPI | `/chat`、`/chat/stream`、`/rag/reindex`、`/health` |
| P3 | 标准 MCP Server | stdio + JSON-RPC + 工具/资源/提示 |
| P3 | Web 前端 | React + SSE（仅在需要在线演示时） |
| P3 | 向量库扩展 | Milvus/Elasticsearch + 远程知识库 |
| P3 | 多卡/全参 | DeepSpeed/FSDP 配置 |

---

## 7. 测试与验收方案

### 7.1 测试金字塔

| 层级 | 工具 | 覆盖对象 | 是否进 CI |
| --- | --- | --- | --- |
| 单元测试 | pytest | 数据转换、checkpoint 解析、关键词、Reviewer 解析、RRF 打分、配置 | ✅ |
| 集成测试（mock 模型） | pytest + monkeypatch | Orchestrator 路由、RAG 降级、模型 fallback、归档 | ✅ |
| UI smoke | pytest-qt | 启动、发送、异常恢复、关闭线程 | ✅（无 GPU） |
| 真实模型 smoke | pytest `-m gpu` | 4-bit 加载、32 token 生成、图文问答 | ❌（手动/夜间） |
| 训练 smoke | pytest `-m gpu` | 2 样本 1 step、保存/重载 | ❌（手动/夜间） |
| 回归评测 | 独立脚本 | RAG 50 QA、生成 50 条人工/LLM 评分 | 按需 |

### 7.2 建议新增的测试用例

| 测试文件 | 用例 | 目的 |
| --- | --- | --- |
| `tests/test_data.py` | CSV → JSON 字段、vision 标记、空 caption 过滤 | 数据格式回归 |
| `tests/test_checkpoint.py` | 最终 adapter / 最新 checkpoint / 无 checkpoint | 加载逻辑 |
| `tests/test_summary.py` | 关键词命中、误触发、文件名 slug | 归档行为 |
| `tests/test_reviewer.py` | PASS/RETRY/中文/异常格式 | 质检解析 |
| `tests/test_rag_fusion.py` | RRF/权重/去重/空结果 | 检索排序 |
| `tests/test_rag_degrade.py` | 缺 BM25/缺 reranker/空目录 | 降级路径 |
| `tests/test_orchestrator.py` | 简单问题跳过检索、知识问题检索、RETRY 上限 | 编排路由 |
| `tests/test_ui_smoke.py` | 启动、发送、异常恢复、关窗 | UI 稳定性 |

### 7.3 端到端验收清单

| # | 场景 | 通过标准 |
| --- | --- | --- |
| 1 | 无 LoRA 启动 | 根 UI/5-Agent 均提示使用基座，可对话 |
| 2 | 有 LoRA 启动 | 显示 adapter 路径，回答正常 |
| 3 | 图片问答 | 回答包含图片内容 |
| 4 | 知识库问答 | 返回 `[Doc n / source]` 引用 |
| 5 | 空知识库 | 提示未检索，不崩溃 |
| 6 | 归档 | 显式命令生成 Markdown，含问题/回答/计划/证据/历史 |
| 7 | 异常恢复 | 模型异常/文件不存在后按钮恢复 |
| 8 | 关窗 | 生成中关闭无崩溃 |
| 9 | 并发 | 多请求排队，不 OOM |
| 10 | 测试 | `pytest` 全绿 |

### 7.4 建议指标目标

| 指标 | 当前 | 建议目标 | 测量方式 |
| --- | --- | --- | --- |
| 冷启动 | 未测 | < 60s（本地模型 + 索引缓存） | `time` |
| 首 token | 未测 | < 5s（4bit / RTX 4060，需实测校准） | 流式时间戳 |
| 简单问题 P95 | 未测 | < 10s | trace |
| 知识问题 P95 | 未测 | < 30s | trace |
| RAG Recall@5 | 未测 | ≥ 0.8（50 QA 自建集） | 评测脚本 |
| 引用准确率 | 未测 | ≥ 0.8 | 人工/LLM 评分 |
| UI 异常恢复 | 无 | 100% 回到可发送 | pytest-qt |
| 核心单测覆盖 | 0 | ≥ 60% | coverage |
| 显存峰值 | 未测 | ≤ 7.5GB | `torch.cuda.max_memory_allocated` |

> 以上目标值是建议值，不是承诺；需要在目标机器上用统一评测集校准。

---

## 8. 演进路线图

| 阶段 | 周期 | 目标 | 关键任务 | 验收 |
| --- | --- | --- | --- | --- |
| P0 恢复可运行 | 1–2 天 | 新环境能启动、能推理 | 下载基座、重建 venv、锁依赖、修 `lora.py`/UI fallback、包化 `multi_agent`、README 对齐 | 基座模式与 LoRA 模式均可启动 |
| P1 质量与体验 | 1–2 周 | 可评测、可多轮、可流式 | 训练重跑 + 验证集 + 自动指标；RAG 评测集；统一 RAG；多轮历史；流式/取消；归档显式化 | 指标报告 + UI 体验验收 |
| P2 工程化 | 2–4 周 | 可维护、可观测、可扩展 | 配置化、日志/trace、知识库管理、adapter 选择、pytest、可选 FastAPI | 单测覆盖 ≥ 60%，API 可用 |
| P3 规模化 | 长期 | 服务化/平台化 | 标准 MCP、Web 前端、Milvus/ES、多卡/全参、LLM-as-a-Judge | 按业务目标验收 |

### 最小行动清单（按顺序）

1. 下载 `qwen3-vl-4b-instruct/`，重建 `.venv`，锁定已验证版本。
2. 先让根 UI 在无 LoRA 时回退基座，确保“能启动”。
3. 跑一次 LoRA（1 epoch 即可）验证训练→保存→重载→推理链路。
4. 修 `requirements`（modelscope/pandas/huggingface_hub/langchain-huggingface/PySide6）。
5. 增加 `multi_agent/__init__.py` 与 `python -m multi_agent.main_app`。
6. 加 8 个核心 pytest 用例，先覆盖数据、归档、Reviewer、RAG 融合。
7. 建 50 条中文 RAG QA，记录 Recall@5/MRR 基线。
8. 统一三套 RAG 与三套 UI 组件，消除重复。
9. 加多轮历史 + 流式输出 + 取消。
10. 最后再考虑 FastAPI/MCP/Web 前端。

---

## 9. 总结

1. **这是一个“完整度很高的工程原型”，不是“可交付产品”**。它已经打通数据、训练、推理、RAG、Agent、桌面端，但当前工作区缺基座/环境/权重，无法直接复现。
2. **项目的技术亮点是真实的**：8GB 显存下的 4-bit + PEFT 组合、四种方案横向对比、混合检索与降级、Reviewer 重写闭环、三套 UI，这些都是可讲清楚的工程内容。  
3. **最需要补的不是更多功能，而是“可复现 + 可评测 + 可维护”**：先把启动链路修好，再建评测集，再谈服务化与 Web 化。

建议的下一步：先完成 P0 的 5 项（基座/环境/依赖/包结构/UI fallback），然后用一次 LoRA 训练和 50 条 RAG QA 建立基线；基线稳定后，再做多轮、流式、统一 RAG 和配置化。这样每一步都有可验证的结果，不会陷入“功能越加越多、但没人能跑起来”的状态。

---

## 附录

### A. 文件职责映射

| 文件 | 职责 | 当前状态 |
| --- | --- | --- |
| `lora.py` | 标准 LoRA 训练与验证 | 已补逗号，可编译 |
| `MotLoRA.py` | MoT-LoRA 训练与验证 | 可编译，自定义层需实测 |
| `MoeLORA.py` | MoE-LoRA 训练与验证 | 可编译，自定义层需实测 |
| `AdapterTuning.py` | IA3 训练与验证 | 可编译，官方 IA3 |
| `test.py` | 基座 + LoRA 推理 DEMO | 无 checkpoint 会报错 |
| `main_app_ui.py` | 纯 FAISS RAG 桌面端 | 无 LoRA 会报错，异常路径需补 |
| `main_langchain_ui.py` | LCEL RAG 桌面端 | 无 LoRA 会报错 |
| `multi_agent/main_app.py` | 5-Agent 桌面端 | 需在 `multi_agent/` 下运行 |
| `multi_agent/multi_agent.py` | Agent 角色与编排 | 核心逻辑 |
| `multi_agent/model_client.py` | 模型单例与推理 | 有基座 fallback |
| `multi_agent/rag_pipeline.py` | 混合检索 | 核心检索 |
| `multi_agent/tools.py` | 会话归档 | LangChain tool |
| `download_data2csv.py` | COCO 下载 | 需网络 |
| `csv2json.py` | CSV → JSON | 固定路径 |
| `download_model.py` | 基座下载 | 固定仓库名 |

### B. 推荐目录结构（中长期）

```text
Qwen3-VL-MoeLORA/
├── pyproject.toml
├── configs/
│   ├── app.yaml
│   ├── train_lora.yaml
│   ├── train_mot.yaml
│   ├── train_moe.yaml
│   └── train_ia3.yaml
├── src/
│   └── qwen3vl_app/
│       ├── __init__.py
│       ├── config.py
│       ├── llm/
│       │   ├── model_client.py
│       │   └── prompts.py
│       ├── rag/
│       │   ├── loader.py
│       │   ├── retriever.py
│       │   └── evaluate.py
│       ├── agents/
│       │   ├── orchestrator.py
│       │   └── roles.py
│       ├── services/
│       │   ├── chat_service.py
│       │   └── session_store.py
│       ├── ui/
│       │   ├── main_window.py
│       │   ├── widgets.py
│       │   └── theme.py
│       └── api/                  # 可选
├── training/
│   ├── data.py
│   ├── peft_factory.py
│   └── train.py
├── scripts/
├── tests/
├── data/                         # 数据产物，不入库
└── output/                       # 训练产物，不入库
```

### C. 依赖清单建议

| 层 | 建议内容 | 说明 |
| --- | --- | --- |
| 基础 | `torch` / `torchvision`（cu126 索引）、`transformers==4.57.6`、`peft==0.21.2`、`accelerate==1.15.0`、`bitsandbytes==0.50.2`、`qwen-vl-utils==0.0.14` | 以 README 历史环境为基线，锁定版本 |
| 数据 | `pandas`、`huggingface_hub`、`modelscope` | 当前顶层未声明 |
| RAG | `langchain==1.4.7`、`langchain-community`、`langchain-core`、`langchain-text-splitters`、`langchain-huggingface`、`faiss-cpu==1.15.1`、`rank-bm25==0.2.2`、`sentence-transformers==5.7.0`、`pypdf` | 子模块需补 `langchain-huggingface`/`pypdf` |
| UI | `PyQt5==5.15.11` | 子模块误写 `PySide6` |
| 训练 | `datasets`、`swanlab==0.10.3`（含 dashboard） | SwanLab 离线模式需明确 |
| 开发 | `pytest`、`pytest-qt`、`coverage`、`ruff` | 当前无测试配置 |
| 版本管理 | `requirements.lock` 或 `uv.lock` | 保证可复现 |

### D. 本次核验证据

| 命令/检查 | 结果 |
| --- | --- |
| `python -m compileall -q .` | 退出码 0，全部 Python 文件语法通过 |
| `ls qwen3-vl-4b-instruct` | 无输出，目录不存在 |
| `ls output/Qwen3-VL-4Blora` | 空目录 |
| `wc -l lora_train_2026-12-10.log` | 23 行；最后可见进度 42/310；无完成标记 |
| 训练日志关键字 | `Please install swanboard to use 'local' mode` |
| `data_vl.json` | 500 条 |
| `data_vl_train.json` / `data_vl_test.json` | 496 / 4 条 |
| `coco_2014_caption` | 148 张 jpg |
| `rag_data/` | 不存在 |
| `multi_agent/knowledge_base` | `sample.md` 1 个 |
| `multi_agent/output/reports` | 2 份 Markdown |
| `.venv` | 不存在 |
| `tests/` / `conftest.py` / pytest 配置 | 不存在 |
| `git status` | README、lora.py、main_app_ui.py、main_langchain_ui.py、model_client.py、test.py 有修改；`qwen3-vl-4b-instruct/README.md` 显示删除；`data_vl_train/test.json` 未跟踪 |

> 本文档只做分析与建议，没有修改任何代码，也没有提交 git。  
> 建议把本文档作为改造清单使用：每完成一项，在对应表格后补充“实测结果/日期”，避免文档再次与代码漂移。