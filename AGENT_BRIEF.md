# AGENT_BRIEF — Hermes Lite

按 `SKILL.md`（build-ai-agent）第 0 节先写 brief，再写代码。本文件是这台 agent 的宪法：
后续任何架构取舍，先回到这里对齐。

## 1. 四问四答

| 问题 | 选择 | 落地影响 |
|---|---|---|
| 形态 | 单用户个人助理（本机 CLI） | 不做多租户、不做看板、不做权限体系；数据全在本地 |
| 自主度 | `on the loop`：自动跑、可审计、可回滚 | 有审批门 + JSONL 审计 + 自动改写快照；不追求完全无人值守 |
| 边界 | 本地进程（工作区目录 + 受控子进程），预留容器化 | 安全边界定位在 OS/进程层，prompt 不是边界 |
| 成功判据 | 见第 3 节，全部可测 | 测试与 demo 直接映射验收项 |

默认值采用 SKILL.md 第 3 节：单轮 50 轮次、记忆 nudge 10 轮、skill nudge 10 次工具迭代、
`MEMORY.md` 2200 字符 / `USER.md` 1375 字符、审批超时 300 秒、goal 循环 20 轮。

## 2. 本次范围（MVP+）

做：

- **Step 1** 会话循环：provider 抽象（OpenAI 兼容 + mock）、轮次预算、Ctrl-C 取消、工具超时、成本记录；
- **Step 2** 工具层：注册表、工具集、JSON Schema 校验、核心常驻 + 延迟披露（`tool_search`/`tool_describe`/`tool_call`）；
- **Step 3** 记忆：语义记忆（`MEMORY.md`/`USER.md`，冻结快照 + 字符预算 + 威胁扫描）、情景记忆（SQLite FTS5，trigram/双字分词，零 LLM 检索）；
- **Step 4** Skill：目录 + `SKILL.md` 三层加载、provenance、安装隔离扫描、Curator 状态机（只归档、可回滚）；
- **Step 5（部分）** 后台复盘（记忆/技能两个触发器）+ goal 目标续跑（judge + 轮次上限）；
- **Step 8（MVP 版）** 审批门（硬底线 / YOLO / 询问）、YOLO 冻结、凭证剥离、审计日志、注入扫描；
- **Step 7（仅 CLI）** 交互式 CLI + 单次执行 + JSON 事件流。

不做（写进路线图，避免半成品）：

- Step 6 持久队列 / 多 agent 看板（`delegate_task` 留到 v2，且必须独立 OS 进程）；
- IM / HTTP / MCP 接入面；
- 向量库、LLM 摘要式检索（检索只走 FTS5 原文）。

## 3. 成功判据（可测）

1. 能独立完成「读一个文件 → 改一行 → 跑测试 → 报告结果」（mock provider e2e 可复现）；
2. Ctrl-C 立刻中断，且不留半写文件（原子写测试）；
3. 超轮次预算时有明确错误，不静默截断；
4. 重启进程后仍记得用户偏好（语义记忆 + 会话恢复）；
5. 第 20 轮仍遵守第一轮约定（记忆快照冻结测试）；
6. 新增工具只改一个文件，条件不满足的工具不出现在模型可见 schema；
7. 记忆写入与 skill 安装能识别注入样本；
8. 危险命令在 YOLO 下仍被硬底线拦截；
9. 子进程拿不到 provider 密钥；
10. 自动改写有快照、可 restore、可 dry-run；
11. 每次工具调用都有审计记录（输入输出摘要）。

## 4. 数据载体

只用两种：SQLite（结构化/可查询）+ Markdown（人可读/可 diff）。

```
<AGENT_HOME>/            # 默认 <cwd>/.hermes-lite
  MEMORY.md              # agent 自己的笔记（2200 字符）
  USER.md                # 用户画像（1375 字符）
  sessions.db            # 消息、FTS5 索引、goal、skill 使用记录
  skills/                # 用户安装 + agent 自创 skill
  audit/YYYY-MM-DD.jsonl # 审计日志
  state/                 # 快照、goal、curator 状态
```

## 5. 风险与取舍

- 单用户本地进程 → 威胁模型以「模型被注入后乱用工具」为主，靠 OS 边界 + 审批 + 审计兜底；
- 无长任务队列 → 长任务在单进程内用轮次预算截断，可续跑（goal），不假装持久；
- 后台复盘跑在 daemon 线程里，但使用**独立的 provider 对象**与独立预算，失败静默跳过，绝不拖垮主流程。
