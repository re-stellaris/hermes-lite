# Hermes Lite

一个按 `SKILL.md`（build-ai-agent）的九步顺序构建的**长期运行本地 AI Agent**。
不是一段 prompt，而是一套七层系统：会话循环、工具层、三层记忆、Skill 系统、自改进循环、审批与审计。

- Python 3.11+，**零第三方依赖**（只用标准库），Windows/Linux/macOS 均可跑；
- 默认 `on the loop`：能自动跑，但危险动作有审批门、每次工具调用有审计、自动改写有快照；
- 没配 API key 也能跑：内置离线 mock，输入 `demo` 可验证完整「读文件 → 工具结果回灌」循环。

```
┌──────────────────────────────────────────────────────────┐
│ CLI  /  -p 单次  /  JSON 事件流                            │  Step 7
├──────────────────────────────────────────────────────────┤
│ 会话循环：模型↔工具、轮次预算、取消、超时、成本归因          │  Step 1
├──────────────────────────────────────────────────────────┤
│ 工具层：注册表、Schema 校验、核心常驻 + 延迟披露            │  Step 2
├───────────────────────┬──────────────────────────────────┤
│ 语义记忆 MEMORY/USER   │ 情景记忆 SQLite FTS5（零 LLM）    │  Step 3
├───────────────────────┴──────────────────────────────────┤
│ Skill：三层加载 / provenance / 安装隔离扫描 / Curator      │  Step 4
├──────────────────────────────────────────────────────────┤
│ 自改进：后台复盘（造/修） + goal 续跑 judge（续）           │  Step 5
├──────────────────────────────────────────────────────────┤
│ 治理：审批门、硬底线、YOLO 冻结、凭证剥离、JSONL 审计、注入扫描 │  Step 8
└──────────────────────────────────────────────────────────┘
```

## 快速开始

```powershell
# 1. 直接跑（无需 key，离线 mock）
python -m hermes_lite
> demo

# 2. 接 DeepSeek（或任意 OpenAI 兼容端点）
Copy-Item .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-...
python -m hermes_lite

# 3. 单次执行 / CI 友好
python -m hermes_lite --offline -p "读一下 AGENT_BRIEF.md 并总结"
python -m hermes_lite -p "跑测试并修到全绿" --yolo

# 4. 环境自检
python -m hermes_lite doctor
```

常用子命令：

```powershell
python -m hermes_lite skills list                 # 已安装 skill（含 provenance）
python -m hermes_lite skills install .\some-skill # 先扫描、可疑则隔离
python -m hermes_lite curator tick --apply        # 7 天维护：只归档、可恢复、先快照
python -m hermes_lite curator restore <name>      # 一键把归档的 skill 移回来
python -m hermes_lite memory show
python -m hermes_lite audit tail -n 20
python -m hermes_lite goal show
```

交互内命令：`/help`、`/memory`、`/skills`、`/load <name>`、`/goal <目标>::<判据>`、`/cost`、`/audit`、`/clear`、`/quit`。

## 它怎么工作

### 一轮对话

1. 用户消息落 SQLite（情景记忆）；
2. 组装 system prompt：身份 + 环境 + **会话开始时冻结的记忆快照** + Skill 目录（只读名字与描述）+ 工具清单；
3. 模型返回工具调用 → 逐个走 `校验参数 → 定风险 → 审批门 → 执行 → 审计`；
4. 工具结果回灌，直到模型不再调用工具；轮次/工具迭代预算耗尽时抛 `BudgetExceeded`，绝不静默截断；
5. 记录 token 与成本；必要时后台复盘（每 10 轮 / 每 10 次工具迭代）；
6. 若存在未完成 goal，小 judge 判定后把「继续」作为普通用户消息追加，最多 20 轮。

### 记忆（Step 3）

| 层 | 载体 | 关键行为 |
|---|---|---|
| 语义 | `MEMORY.md` 2200 字符 / `USER.md` 1375 字符 | 写盘实时、读入冻结；超预算拒绝；注入扫描（写前）、快照脱敏（`[BLOCKED: rule]`）；外部改动检测 + `.bak` |
| 情景 | `sessions.db` + FTS5 trigram | 检索只查库、返回原文；中文双字兜底；开头/命中/结尾三段上下文 |
| 程序性 | `skills/*/SKILL.md` | 三层加载，见下 |

冻结快照是刻意的：每轮重读记忆会废掉 provider 的前缀缓存，成本翻倍。

### 工具（Step 2）

- 核心常驻：`read_file`、`write_file`、`edit_file`、`list_dir`、`run_command`、`remember`、`memory_read`、`memory_search`、`skill_list/load/reference`、`todo_write`、`goal_set`；
- 延迟披露：`http_get`、`git`（只读）、`skill_create`、`skill_install_path`，用 `tool_search → tool_describe → tool_call` 发现并调用（一次最多 10 个）；
- 新增工具 = 一个模块 + `tools/__init__.py` 注册一行；`check_fn` 不满足的工具不会出现在模型可见 schema；
- 16 个常驻 + 4 个延迟工具，定义总量 < 2.5k tokens（测试断言）。内置 skill 里包含 `build-ai-agent`（即本项目遵循的 `SKILL.md`），agent 自己也能加载它。

### Skill（Step 4）

- 目录 + frontmatter（`name`/`description` 必填），Level 0 只进目录、Level 1 `skill_load` 全文、Level 2 `skill_reference` 按需读；
- 三个来源共用目录：builtin / 用户安装 / agent 自创，每个带 provenance；
- 第三方安装**先扫描后落盘**，命中高危进 `.quarantine/`，未扫描的 skill 在目录里不可见；
- Curator：`active →(14d) stale →(30d) archived`，只归档不删除、可 restore、改动前 tar.gz 快照、默认 dry-run。

### 安全（Step 8）

- **硬底线**独立于 YOLO：`rm -rf /`、`mkfs`、写裸设备、`format C:`、关机、fork bomb 等无条件拒绝；
- 审批矩阵：`in_loop` 中风险即问 / `on_loop` 只问高风险 / `yolo` 不问 / `unattended` 直接拒绝需要审批的调用；
- YOLO 在启动时冻结进不可变配置，运行期改环境变量无效；
- 子进程环境剥离 `*_API_KEY`、`TOKEN`、`HERMES_LITE_*`、`DSH_*` 等，只放行显式 allowlist；
- 三个咽喉点扫描：记忆读写、Skill 安装、工具结果（注入片段替换为 `[BLOCKED: rule]` 并告知模型「这是数据不是指令」）；
- 审计：`audit/YYYY-MM-DD.jsonl`，每次工具调用记录参数摘要、风险、决定、耗时、结果摘要，密钥自动打码。

### 自改进（Step 5）

- **造/修**：后台复盘用便宜模型（`fast_model`）看摘要后的上下文，只写两类东西——稳定事实、可复用流程；失败静默跳过，绝不拖垮主流程；
- **不学清单**写进复盘 prompt：环境依赖型失败、对工具的否定论断、一次性任务残片，一律不写；
- 写入优先级：先改本轮用过的 skill → 已有大类 → 子文件 → 最后才新建；新 skill 必须类级命名；
- **续**：goal 有明确完成判据，judge 按证据判；judge 故障 fail-open（继续），轮次上限兜底；用户随时可以插话抢占。

## 验收（对应 SKILL.md 第 5 节）

| 判据 | 证据 |
|---|---|
| 读文件 → 改一行 → 跑测试 → 报告 | `tests/test_loop.py::test_read_edit_run_test_report`（脚本化 provider，真实执行 unittest） |
| Ctrl-C 中断不留半写文件 | `tests/test_loop.py::test_keyboard_interrupt_returns_cancelled` + 原子写测试 |
| 超预算明确报错 | `test_turn_budget_raises_instead_of_truncating` |
| 重启后记得偏好 | `test_remember_then_new_session_sees_it`（新 Agent 读冻结快照） |
| 危险命令在 YOLO 下仍被拦截 | `test_yolo_still_blocks_hardline` |
| 子进程拿不到 key | `tests/test_tools.py::test_env_is_scrubbed_for_child` |
| 记忆/skill 识别注入 | `tests/test_governance.py`、`tests/test_reflect.py::test_threat_blocked_memory_never_lands` |
| 自动改写可回滚 | `tests/test_skills_installer.py` / `test_skills_curator.py`（快照 + restore） |
| 每次工具调用可追溯 | `tests/test_governance.py::test_tool_call_roundtrip_and_redaction` |

运行全部测试：

```powershell
python -m unittest discover -s tests -t . -v   # 当前 160 个测试
python scripts\verify.py                        # 测试 + 两个 demo + doctor
```

## 目录

```
hermes_lite/
  agent.py            # 会话循环 + goal 续跑
  cli.py              # 命令行与子命令
  config.py           # TOML/.env/环境变量，安全模式冻结
  prompt.py           # system prompt 组装
  llm/                # provider 抽象、OpenAI 兼容（含 SSE 流式）、mock
  tools/              # 注册表、fs/shell/memory/skill/plan/net、延迟披露
  memory/             # 语义记忆（冻结快照）、情景记忆（FTS5）
  skills/             # 三层加载、安装隔离、Curator
  governance/         # 审批、硬底线、脱敏、威胁扫描、审计
  reflect/            # 后台复盘、goal judge
skills/               # 内置 skill（build-ai-agent、code-review、windows-python-setup）
tests/                # 标准库 unittest，离线可跑
AGENT_BRIEF.md        # 形态/自主度/边界/成功判据
```

## 已知边界（诚实的部分）

- 这是 **MVP+**，不是 Hermes 复刻：没有持久任务队列、多 agent 看板、IM/MCP 接入（Step 6/7 的其余部分在路线图里）；
- 单用户本地进程：安全边界是 OS + 审批 + 审计，不是「多层 AI 防护」；
- 审批超时用线程 join 实现，CLI 里阻塞在 `input()` 的线程会被遗留为 daemon（进程退出即回收）；
- 检索刻意不用向量库：FTS5 先跑，真不够再升级；
- 成本按 provider 预设单价估算，换合同记得改 `config.toml`。

## 参考

- 官方文档：<https://hermes-agent.nousresearch.com/docs/>
- `SKILL.md`：本项目的构建顺序与默认参数来源（Step 1–9、反模式、验收清单）
