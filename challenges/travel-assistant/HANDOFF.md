# 旅游攻略助手 · 项目记忆与交接

更新时间：2026-12-02

> 新对话先读本文件，再读 `docs/ANIMAL_CANVAS_DESIGN.md` 和 `CHANGELOG.md` 最新条目。
> 本文件只记录当前状态，不包含任何 API Key、密码或私密配置内容。

## 0. 新对话接续导航（20261202 版）

### 当前基线

- 当前工作基线为 **v1.8.0**，当前源码交接包为项目目录内的 `travel_assistant_v1.8.0_20261202.zip`。`travel_assistant_20261202.zip` 仍是 v1.6.5 历史交接包；历史版本与问题演进见 `CHANGELOG.md` 和下文各节。
- 既有能力：动作路由与版本归档、局部修复、预览质量门禁、搜索限速/重试/缓存、稳定住宿基地、连续住宿、偏好减法与住宿排斥、每日状态对话、预算额度与价格缺口。
- 旧库热修复：历史 `plans.party_size/travel_mates` 的 `NOT NULL` 会在创建未知人数计划时返回 500。启动迁移现以事务重建该表，仅放宽两列并保留旧行、索引、触发器和外键；真实页面已成功创建“海南一日游”，两字段均为 `NULL`。迁移前备份为 `data/backup/travel_before_nullable_20261201_174549.db`。
- 首次 `intake` 支持自然肯定、“确认并生成/继续补充”按钮和只读质疑，依次补问核心信息、餐饮区间、酒店品牌/星级及游乐比例；`Conversation.intake_state` 跨消息和重启保存意图、`confirmation_scope/default_fields/pending_choices` 及 `current_explicit/confirmed/historical/assistant_default` 字段来源。待选餐饮未完成时禁止生成，首次合格才落板，已有画板的卡片与计划配置均在确认后事务应用。
- `DayWindow` 保存 `lodging_only/end_after_lunch/end_after_dinner`。只住宿、只晚上住宿、午饭后返程和晚饭后返程均约束骨架、LLM 微调、首次落板、预览及确认接口；手工编辑时间窗保留字段。
- `party_size/travel_mates` 可空。人数未知时不默认 1 人或情侣，不计算房间数、每人每餐和按人数扩大的档位总价。午餐/晚餐分别围绕上午/下午景点，同商圈优先，默认 5 公里且可配置；超半径餐饮记缺失，不塞远端候选。住宿设施词在搜索和组装双层排除。
- 普通聊天显式包含原始首尾日要求、实际覆盖和确定性差异；旧计划可从历史用户原文恢复要求。画像事件同时间戳改用 SQLite `rowid` 确定插入顺序，固定反例通过。
- 当前版本为 **v1.8.0 一日游组合编排版**：支持三个无序景点的车站往返、补两餐、真实顺路预览与确认；保留 v1.7.1 免链接搜索建卡和 v1.7.0 多层偏好决策。
- 卡片详情继续由 `FlowCanvas` 克隆为 `body` 直挂的固定浮层，`z-index: 3000`；画板连线顺序、视觉和动画合同未改变。
- 当前验证：**363 项 Python 测试 + 62 个子测试通过**，静态检查 0 错误，画板重置及八套隔离 Playwright 验收通过，零 JavaScript 页面错误。组合编排真实高德默认时间窗正确阻止，延长时间后真实应用通过；新建卡片真实高德名称搜索和既有真实 DeepSeek/高德 16 项检查均通过，原始库不变。
- 真实海南隔离验收 13 项检查全过：9 张真实 POI 卡、5 条路线、20.0 公里/212 分钟，首日/末日、未知人数、住宿设施与餐饮半径均合规；第 2 天两处 5 公里内无合格餐饮已明确列为缺失，未宣称全部槽位完整。原始 `data/travel.db` 各表行数前后完全一致。
- `HANDOFF.md` 就是本项目记忆文件。新对话先读本节和第 2 节规范，再读 `CHANGELOG.md` 最新条目及 `docs/DEVELOPMENT.md` 的设计合同。

### 一日游组合编排与执行真实性（v1.8.0）

- 最新真实杭州对话 `conv_e7ca8823e5c6` 的六条用户消息原先全被分为 `chat`，助手反复承诺检索和预览但无执行产物。本轮只读分析原库，没有改写该会话；以相同三张无序卡建立隔离回归和真实验收。
- `compose_day` 优先于模型只读建议，支持找餐厅、串联、排序和起终点；普通聊天若无执行产物却承诺检索、预览或写入，会替换为确定性未执行说明。搜索和预览直接执行，最新真实预览可通过“确认”应用，确认重算签名与质量；`pending_compose` 保存未完成原文。
- `day_composer.py` 只接受同一天恰好 3 个无日期/槽位的景点。杭州站通过 `station/150200` 精确核验，比较 6 种排列和两餐绕行，槽位为 `景点→午餐→景点→景点→晚餐`。普通餐饮质心规则不变，组合通过 `meal_anchor_overrides` 明确午餐看第一个景点、晚餐看第三个景点及返程点。
- 预览含 5 张常规卡、1 张“行程锚点”卡和 6 条路线；锚点不计景点、停留和画板节点。应用后 5 节点、4 条内部连线，`active_routes` 包含锚点路线，地图显示起终点，PDF 保留往返段。聊天确认后刷新消息，旧确认按钮消失，锚点不在普通卡片带中重复展示。
- 真实高德默认 09:00–20:00 场景合计 **702 分钟**，超时 **42 分钟**，因此无可应用预览且原画板不变。`tools/verify_day_composition_live.py --extend-window` 延至 22:00 后真实应用成功：南宋御街→景阳观(河坊街店)→太子湾公园→西溪国家湿地公园→肯德基(西溪周家村店)→杭州站，6 卡（含锚点）、6 路线、5 节点、4 连线，20:42 返回；原始库各表行数前后完全一致。
- 验证：**363 项 Python 测试 + 62 个子测试**、静态检查 0 错误、画板重置及八套隔离浏览器全部通过，零 JavaScript 页面错误。新增 `tests/test_day_composition.py` 与第八套 `tools/test_day_composition_browser.cjs`，覆盖原始请求、真实预览、文本确认、超时、空话门禁和地图双锚点。
- 当前源码包 `travel_assistant_v1.8.0_20261202.zip` 共 **185 个文件**，单一同名顶层目录，排除 `.env`、真实数据、模型、虚拟环境和 `node_modules`。解压副本通过 363 项测试及 62 个子测试、静态检查和画板重置；无 `.env` 实际启动的 OpenAPI 版本为 1.8.0，首页、创建计划/卡片及首次 intake 均通过。

### 新建卡片自动搜索（v1.7.1）

- 「添加卡片」和卡片库「＋ 新建」的名称输入框按当前计划目的地自动搜索景点、餐厅和住宿；500ms 输入防抖、Enter 立即搜索，候选展示名称、分类、地址和演示标记，用户明确选择后再创建。
- 新增 `GET /api/plans/{plan_id}/place-search` 与 `POST /api/plans/{plan_id}/cards/from-place`。创建只提交原查询、POI ID 和可编辑字段，后端重新核验候选，不接受网页提交图片 URL；自动保存真实来源、坐标、`CardInterest` 和同一 POI 的可用配图。
- 高德官方名称最后一段用于主景点排序，“杭州西湖风景名胜区-太子湾公园”优先于“太子湾公园-小教堂”等内部子景点。无结果、未配置或服务失败时展开手动来源录入，主卡非空来源合同不变。
- 验证：**358 项 Python 测试 + 62 个子测试**，静态检查 0 错误，画板重置及七套隔离 Playwright 全部通过，零 JavaScript 页面错误。真实高德查询返回带坐标和来源的候选，全名搜索的主景点排首位；独立临时计划中完成选择、免链接建卡，未修改真实 `data/travel.db`。

### DeepSeek 多层偏好决策与负反馈修复（v1.7.0）

- 最新真实会话 `conv_df3288d21ff5` 暴露餐饮未选就生成、酒店和玩法不匹配、抱怨被学成正向历史文化。本轮未重放或改写该会话及真实数据库，新增 `tests/test_deepseek_preference_decisions.py` 固定同类原文和反向夹具。
- `intake_semantics.py` 由 DeepSeek 输出 `confirmation_scope/default_fields/pending_choices`；字段级“玩法按照你说的”不再等于整份确认，餐饮未选择/委托/放弃前禁止生成。助手建议比例使用 `assistant_default`，不再标成用户明确输入。
- 新增 `deepseek_decisions.py`：生成偏好检索、比较真实城市覆盖选择基地、复核行程和分析负反馈。排程器接收完整偏好；代码验证候选城市、证据、查询和模型结论，模型不能撤销硬约束或与已核验证据矛盾。
- 酒店按品牌或四/五星满足其一核验；高德分类也提供星级线索。池中有娱乐证据时至少保留一张娱乐卡，千古情/演艺/水世界均可计入；多个餐饮类型逐类覆盖。偏好餐饮进入同一锚点 around 检索，城市、5 公里半径、首尾日和局部范围不放宽。
- 首次生成任一必需槽位缺失都不得落板，不再因空画板理论缺失更多而把半成品视为改善；同时修复空景点槽进入餐饮覆盖检查时的 `NoneType` 崩溃。
- 负反馈按当前原文证据区分好恶，移除冲突兴趣，不再把被抱怨的博物馆学成正向偏好；普通回复以当前卡片核对用户说法，没有明确修改时保持只读，明确更换仍先预览。
- 验证：**351 项 Python 测试 + 62 个子测试**、静态检查、画板重置和七套隔离浏览器全过，零 JavaScript 页面错误。`tools/verify_preference_decisions_live.py` 真实验收 16 项全过：5 张完整卡、三亚黎客国际酒店、千古情/大东海、椰子鸡与东海龙宫，海鲜和本地特色均覆盖，负反馈事实表达正确，原始数据库各表行数不变。
- 既有 `5045` 服务需重启后加载 v1.7.0；1202 源码包未重新生成。

### 口碑摘要左边距与标题精简（v1.6.5）

- `.rep-cred > summary` 与 `.rep-sources > summary` 增加 `padding: 4px 10px 4px 12px`，让“可信度”和“依据”的首字与边框保持明确间距，展开箭头位置不变。
- 可信度摘要由“可信度 N 分是怎么算的”精简为“可信度 N 分”，展开仍展示六因子和权重。
- 浏览器几何断言新增 `leftInset >= 8px`，同时验证长文字仍在 span 和摘要边框内，并检查标题不再出现“是怎么算的”。最终 333 项 Python 测试及 62 个子测试、静态检查、画板重置和六套隔离浏览器全部通过，零 JavaScript 页面错误。

### 口碑面板滚动与摘要文字溢出修复（v1.6.4）

- 悬浮面板和 ★ 弹窗改为标题固定在滚动区外，可信度与依据在框内独立滚动；网格、长链接及说明文本限制最大宽度并自动换行，窄屏下可信度说明独占一行。
- 全局 `controls.css` 将 `<summary>` 设为 flex，原来的匿名文本节点不能可靠收缩。`reputation.js` 现将“可信度 … 是怎么算的”和“依据（…）”包入 `.rep-summary-text`，设置 `flex: 1 1 auto / min-width: 0 / overflow-wrap: anywhere / word-break: break-word`，展开箭头保持独立，不让文字冲出自身边框。
- `tools/test_features_browser.cjs` 同时检查悬浮面板与 ★ 弹窗：展开可信度和依据后，除面板滚动、横向元素、底部可达性外，还注入超长连续数字，直接比较文字 Range、span 与摘要边框，避免只检查外层容器造成漏报。最终 333 项 Python 测试及 62 个子测试、静态检查、画板重置和六套隔离浏览器全部通过，零 JavaScript 页面错误。

### 口碑悬浮面板与博查配置（v1.6.3）

- 主卡片详情的元信息下新增“口碑”行，包含 `plan_id/card_id`，子卡片不显示该入口。鼠标悬浮、键盘聚焦自动打开当前卡片口碑面板，点击可固定；触屏也可使用。
- `reputation.js` 的悬浮面板直挂 `body`，`z-index: 3100`，高于卡片详情的 3000。鼠标从详情行移入面板时，原详情与面板均保持；重复悬停同一张卡只发一次缓存 GET，不自动发搜索 POST。只有点击“口碑分析”才消耗博查次数。关闭详情、平移、缩放或重绘会同步清理。
- 既有 `reputation.py` 分词、TF-IDF、Jaccard 聚类、双五星和六因子可信度算法不变，不覆盖 temp 或当前后端文件，避免影响 v1.6.2 的周边自动修复。
- `tools/bootstrap.py` 将博查列为可选搜索配置，原四项在线规划完整性判断不变；`tools/configure_gui.py` 首次启动和两个配置入口均提供星号密码框、粘贴和旧值保留。用户提供的博查密钥已通过既有原子配置接口写入本机 `.env`，未写入源码、测试、文档或日志；现有 `5045` 服务需重启后读取。
- `tools/test_features_browser.cjs` 新增真实鼠标验收：先分析并缓存，再悬浮“口碑”，断言一次 GET、零搜索 POST、3100/3000 层级、移入面板两层保持、重复悬停不重复请求，并保存悬浮截图复核。
- 本机密钥已做最小真实博查查询：HTTP 200、业务 code 200、返回 1 条公开结果，未输出密钥、请求头或链接。首次较长查询无结果，缩短查询后确认接口和密钥可用。

### 第三轮新对话问题与候选自动修复（v1.6.2）

- 新真实对话 `conv_dc2994704bbe` 的原始需求为海南 3 天、首日只晚上住宿、末日晚饭后返程、总预算 1.5 万。旧逻辑只试排一次就展示失败卡片，随后又把继续修复请求当成普通聊天，并重复询问已知天数和可选人数。
- 只读核查确认直接原因是候选城市错配：9 个景点和 6 家酒店在海口，但仅有 3 家餐厅全在三亚。装配器选出海口基地后过滤掉全部餐厅，已有候选池又阻止同城补搜，最终 4 个餐饮槽位缺失；不是人数未知或高德接口报错。真实计划始终保持 0 卡片、0 路线、0 画板节点、0 连线。
- `assembler.py` 现在即使收到现成候选池，也按每个基地的实际槽位检查城市覆盖，不足时调用现有搜索链补搜并去重；跨城过滤不变。`searcher.py` 新增高德 around 餐饮检索，`candidates.py` 按缺失餐次的上午/下午景点锚点补充近邻候选并避免重复查询。
- 首次生成最多三轮总试排（首轮加最多两轮周边修复），每轮都重新执行模型编号建议、确定性装配和完整质量检查。没有有效锚点、没有新增候选或达到上限即停止，不放宽城市、5 公里餐饮半径、首尾日或预算约束。
- 中间失败试排不再发送给前端。最终成功才预览/落板；最终失败仅保存 `generation_failure`（质量、缺失、尝试和补搜记录）及简短阻塞说明。对最新失败说“继续改进/修到过关”会沿用已确认需求和原始首尾日要求再次修复，普通质疑仍只读。
- intake 新增 `awaiting_confirmation` 状态门：首轮即使 DeepSeek 误报 `confirm/accept_defaults` 也不能跳过需求摘要；旧版已有用户原文的 pending 状态仍可继续确认。计划名称只作展示，结构化 `day_windows` 才是天数事实源；成功摘要不再展示候选数量和模型编号。
- 新增 `tests/test_generation_repairs.py` 和 `tools/test_generation_repairs_browser.cjs`。浏览器夹具复现海口景点/酒店与三亚餐厅错配：3 天需求经补搜后生成 9 张全海口卡片，首日仅住宿、末日晚餐齐全；持续无候选时页面 0 失败卡片，继续改进不反问人数或天数，零 JavaScript 页面错误。
- 本轮只修改实现、测试和文档，没有重放或改写上述真实会话及真实数据库。既有 `5045` 服务需重启后才会加载 v1.6.2。

### 第二轮新对话问题与 DeepSeek 语义录入（v1.6.1）

- 新真实对话 `conv_7edae6f4fcf9` 暴露：每晚预算被当成总预算、模型先算出 600 后误导用户、结构化状态与自然回复冲突、一次扩问 7 项、定性玩法回答不被接受，以及旧字段证据被最新抱怨覆盖。
- `server/intake_semantics.py` 现要求 DeepSeek 输出字段更新、逐字证据、预算候选和确认语义；`server/orchestrator.py` 的 intake 不再把 `_regex_intent` 结果写入字段。DeepSeek 不可用时保持未知并提示，不生成。
- `planning_intake.py` 分开总预算、人均、每餐和每晚，新增 `budget_conflict`；冲突保存双方原话且 `can_generate=false`，只有明确更正才能替换。提问只按缺失项生成，最多 3 个，模型语气回应不得带数字或新增问题。
- 已使用本机真实 DeepSeek 对该会话 5 条用户原文逐条重放，第二次通过全部门禁后才应用。最终保留：2 天、2 人、餐饮 50～300、连锁、4～5 星、每晚 300～2000、游乐 70%（定性）；预算只保留 **1.5 万/600 冲突，等待用户明确选择**，没有自动选择或生成。
- 应用前备份：`data/backup/travel_before_deepseek_intake_20261201_225857.db`。回读确认目标会话 `status=pending`、`semantic_source=deepseek`，原计划和行程实体仍为 0 卡片、0 路线、0 画板节点；仅更新 `Conversation.intake_state` 并写入一条 `intake_reconciliation` 审计事件。
- `tools/reconcile_intake_deepseek.py` 默认只读重放，`--expect-conflict` 可要求冲突门禁，只有显式 `--apply` 才备份并写单会话。测试替身仅存在于 `tests/semantic_fixtures.py` 和隔离浏览器夹具，生产语义录入不调用该替身。

### 海南原始问题修复与只读复核

历史真实计划：`plan_2c1d547b59d1`（海南3日又），对话：`conv_9beff8b4582f`。本轮没有修改该计划或原始数据库。

用户原始输入：“去海南玩，4天，第一天只住宿，第四天午饭后返程。预算1.5万”。此前确认的六项问题——首轮直接生成、首尾日失控、未知人数被默认、大堂误作住宿、餐饮按全天中心点、要求被误述为已执行——均已实现并验收修复。

只读副本现在能确定报告：第 1 天实际有 4 张非住宿卡，第 4 天仍有 2 张不符合午饭后返程的卡。该差异只用于说明历史计划现状，没有把历史卡片改写成合规状态。

原定的固定回归、全量 pytest、静态检查、旧库副本重复迁移、隔离 MOCK 浏览器以及真实海南只读/新建隔离验收均已完成。分支选择性整合范围内的功能已交付；最新对话问题已在 v1.6.0 按下节逐项关闭。

### 最新对话问题本轮实现情况（已关闭）

真实对话 `conv_61e36d1e0e89` 的十条用户原文已固定在 `tests/test_conversation_safety.py`，只读提取用于回归，没有修改该真实计划。本轮按“范围与字段来源优先，再交互/约束/偏好，最后恢复”的顺序完成：

1. **确认交互**：接受“准确”“对”“可以”等自然肯定，提供“确认并生成/继续补充”按钮；历史消息只显示当前有效按钮，质疑时不再机械重复整份摘要。
2. **约束别名**：“第一天只晚上住宿”归入 `lodging_only`，“第二天晚饭后返程”写入 `end_after_dinner`，骨架、质量门禁和确认接口均已覆盖。
3. **范围安全**：疑问和无明确修改的抱怨不进入 `refine`；日期与类型取交集，非目标卡片和空槽冻结，局部天数不得改变，路线优化不添点。范围随预览保存并在应用时重算，模拟 5→1 张卡的误删预览已被后端拒绝。
4. **字段来源**：新增 `intent_provenance.py` 和 `intake_state.field_sources`。模型不得从历史复制核心字段，“2 晚上住”不视为 2 晚，“1 人均每餐”不视为 1 人；只有当前明确的人均预算才乘人数。
5. **偏好与预算**：首轮补问餐饮、住宿和玩法比例，保存 50～300 元餐饮区间、连锁/品牌、4～5 星和游乐 70% 等结构；总额额度不再描述成每餐目标，商户价格/星级无证据时待核实，偏好进入真实候选检索与排序。
6. **语义与自然表达**：模型只给 `action_hint` 和组织语言，确定性代码负责动作、事实和写入；首次确认与预算回复支持模型自然表达及无模型降级，行程数字仍由代码计算。
7. **恢复**：已应用版本保存 `previous_canvas + previous_plan`，新增恢复预览接口和页面按钮，确认后才应用。旧版本缺计划快照时可利用已确认 intake 与归档卡恢复第二天；隔离回归已还原 2 天、2 人、1.5 万及第二天 4 张卡，未修改真实历史计划。

### 发布与运行环境

- 当前目录的 `.venv` 已按 `pyproject.toml` 补装锁定版本 `pytest==9.2.0`、`pytest-asyncio==1.5.0`、`jieba==0.42.1`；旧记录中的 `../.venv/Scripts/python.exe` 在当前机器不存在。Playwright 按文档以 `npm install --no-save --no-package-lock playwright` 安装，浏览器使用本机 Edge 通道。
- 测试服务必须使用临时 SQLite、媒体和 Chroma，且 `MOCK_MODE=true`；不得把真实 `data/travel.db` 当测试库。
- 源码净包不包含 `.env`、真实数据库、Chroma、媒体缓存、日志、模型、虚拟环境或 `node_modules`。收件人需自行配置接口。
- 另有用户明确要求的桌面数据版 `travel_assistant_20261201_with_data.zip`：包含本机 `data/travel.db`、Chroma 记忆库、已下载媒体和灵感素材，便于直接接续当前计划；仍不包含 `.env` 或 API 密钥，首次使用需通过配置界面填写。数据库使用 SQLite backup API 生成一致性快照，不在运行中直接复制数据库文件。全包共 383 个文件，解压后通过 163 项测试及 45 个子测试、静态检查和携带现有对话的实际启动验证。
- `pytest` 仍有 6 条 FastAPI `on_event` 弃用警告，不影响通过；本轮未顺手改生命周期架构。画像同微秒排序问题已通过 SQLite `rowid` 决胜和固定反例关闭。

## 1. 项目概况

- 本机旅游攻略助手：FastAPI + SQLModel/SQLite + ChromaDB，原生 HTML/CSS/JavaScript + Leaflet。
- 默认地址：`http://127.0.0.1:5045/`，启动入口 `run.bat`。
- 核心流程：导入文字/截图 → 提取地点与体验 → 聚类主题 → 核验/推荐 POI → 行程草案 → 画板/地图编辑。
- DeepSeek Flash 用于聊天、攻略文本提取和截图视觉；高德用于城市、POI 与路线。
- 1024 维向量接口是可选项，未配置时退回体验标签聚类；博查/Tavily 用于口碑分析、自动找机位及聊天搜索补充或回退，不是高德搜索的前置条件。首次启动和图形配置包含可选博查密钥。

## 2. 开工规范

- 工作于 `D:\proj` 时，先读 `D:\proj\zs\README.md`、`PROJECTS.md`、`CONVENTIONS.md`。
- 大改动先写/更新设计文档；当前画板设计在 `docs/ANIMAL_CANVAS_DESIGN.md`。
- 不读取、打印、复制或提交 `.env` 和密钥；不要把密钥写入源码、测试、日志或回复。
- 没有 Git 仓库，不要擅自初始化或改变版本管理方式。
- `README.txt` 是用户刻意采用的文件名，**不要改成 `README.md`**。打包、静态检查和文档引用已统一为 TXT。
- GPU 任务必须先走项目群 GPU 门禁；当前 SVG 脚印无需 GPU 或生图模型。
- 浏览器测试使用隔离数据库和 MOCK，不得触碰真实 `data/travel.db`。

## 3. API 配置与真实联调状态

### 配置

- `.env` 已通过本机图形窗口创建并填写完整，当前为在线模式：`MOCK_MODE=false`、`LLM_PROVIDER=api`、`LLM_DISABLE=0`。
- `tools/configure_gui.py` 提供 Tk 星号密码框，支持 Ctrl+V 和“粘贴”按钮；`configure-deepseek.bat` 同步聊天、文本、视觉配置。
- `run.bat` 首次启动、`configure.bat`、`configure-deepseek.bat` 均使用图形配置；取消不会回退到命令行隐藏输入。
- DeepSeek 根地址：`https://api.deepseek.com`；模型：`deepseek-flash`。
- 文本：`INSPIRATION_TEXT_*`；视觉：`INSPIRATION_VISION_*`；旧千问配置仅作兼容回退。
- 主聊天 `DEEPSEEK_THINKING=disabled/low/high/max`，默认 disabled。结构化灵感提取始终关闭思考，避免推理消耗 JSON 输出预算、延迟与截断。
- 真实 API 验证只证明接口与核心链路可用，不代表所有真实素材和行程质量都已验收。

### 已通过的真实请求

- DeepSeek 普通聊天、流式聊天、结构化 JSON。
- DeepSeek 攻略文本提取（“外滩”及体验）、测试图片 OCR（`PARK`）。
- 网页主页、数据库、记忆、网页 SSE 聊天链路。
- 高德城市查询和“外滩”地点搜索。
- 高德 POI 2.0 搜索/详情照片字段、照片下载与 WebP 转换；旧聊天 v3 搜索链路也实测返回照片。验证不输出密钥或图片地址，临时缓存已清理。
- 临时测试计划已删除，联调服务已关闭；没有遗留后台任务。

## 4. 算法现状

### 体验聚类

文件：`server/inspiration_cluster.py`

- 不是 K-means；使用**凝聚层次聚类 + 平均链接 + 最大簇内距离约束**。
- 距离为 `1 - cosine_similarity`；平均距离 `≤0.28` 且合并后簇直径 `≤0.45` 才合并。
- 正/中性体验与负向体验分开；早餐、河边、湿地等明确不同检索场景防止误并。
- 代表点为簇内平均距离最小的 medoid；质心按证据质量加权。
- 重复/转载来源按独立来源组计权，主题权重结合证据、独立来源和用户重要程度。
- 无向量服务时改用活动/环境/氛围标签向量，不把本地标签空间与外部 POI 向量混用。

### 推荐与排程

文件：`server/inspiration_recommend.py`、`server/inspiration_plan.py`

- 灵感推荐总分：`αE + (1-α)G + 0.1Q - 0.1C`。
- `E`=主题体验匹配，`G`=独立来源支持，`Q`=证据质量，`C`=相对交通代价。
- 地点优先 α=0.25，体验优先 α=0.75，综合模式按证据比例动态调整。
- MMR：`0.8×推荐分 - 0.2×与已选地点最大相似度`，用于排程前去重与多样性。
- 排程采用有界插入和局部反转优化，不是精确 TSP，也不是协同过滤。
- 聊天/局部添点另有九维兴趣画像：自然、历史、艺术、建筑、美食、购物、娱乐、摄影、户外。
- 偏好使用事件回放和 EMA：明确好恶 α=0.3，主动添点 α=0.1，`w=e(2p-1)`；普通拖动/删除/自动生成不学好恶；同时间戳按 SQLite `rowid` 的插入顺序回放。

### 聊天动作、预算与版本

- `intake_semantics.py` 由 DeepSeek 按当前回答输出字段更新、逐字证据、预算候选、确认范围、默认委托和待选项；`planning_intake.py` 负责校验合并、缺失提问和冲突状态，不用关键词给 intake 字段赋值。`conversation_actions.py` 负责动作安全，提问不触发行程写入，动作以 `BehaviorEvent` 留痕。
- `deepseek_decisions.py` 负责偏好检索、真实基地选择、结果复核和负反馈分析；`scheduler.py` 接收完整住宿/餐饮/玩法偏好。模型结论必须通过城市、证据、数量和硬约束校验，不能直接写库或推翻已核验事实。
- `planning_rules.py` 保存首尾日约束。`planner.py` 生成受限骨架，`itinerary_quality.py` 检查首尾日、住宿设施与品牌/星级资格、娱乐和餐饮偏好覆盖、餐饮半径、致命搜索失败、整天无活动、必需住宿、首次任一缺失、已有行程缺失/距离恶化、局部范围与天数；首次合格才由 `itinerary_versions.py` 自动落板。
- 已有画板仅在明确整份重建时进入 `generate`；`refine/repair` 冻结非目标卡片和空槽。预览保存画板/计划签名及范围，确认时重算质量，复用 `plan_id + poi_id` 卡片并归档旧卡；已应用版本保存 `previous_canvas + previous_plan`，恢复也必须先预览再确认。
- `assembler.py` 分别用上午/下午活动锚点选择午餐/晚餐，同商圈优先，默认半径 5 公里；超出时写入缺失原因及最近候选诊断。`travel_bases.py` 同时负责住宿设施/排斥词、品牌或星级资格、娱乐证据和餐饮类型覆盖；模型建议不符合这些证据时回退或留缺。
- `searcher.py` 按查询独立容错，带共享限速、退避重试、有界缓存及脱敏失败信息；关键词失败不再丢弃基础候选。
- `travel_bases.py` 的 `Plan.base_stops` 保存城市分段并分城市检索。骨架默认 N 天 N−1 晚；显式只住宿日仍需要住宿，午饭/晚饭后返程日均不安排当晚住宿。`Card.day/end_day` 表示入住/离店日，同一基地复用一家酒店。
- `budgeting.py` 分开总额、用户消费区间、酒店每晚和商户价格，人数未知时不按 1 人估算。`budget_conflict` 保存预算候选、口径及原话，冲突时禁止生成，明确更正后免重填；偏好合并会移除当前明确否定的旧兴趣。旧 SQLite 启动时仅新增缺失列，不自动清理历史数据。
- 普通聊天上下文包含真实能力、每日景点/餐饮/住宿覆盖、缺失槽位、酒店连续晚数、基地城市、实际路线、原始首尾日要求及确定性差异。详细合同见 `docs/DEVELOPMENT.md` 与 `docs/USAGE.md`。

## 5. 行程顺序合同（重要）

文件：`server/canvas_order.py`、`web/static/canvas.js`、`server/orchestrator.py`、`server/mapview.py`

- **日内行程顺序由有向边决定，坐标只负责显示。**
- 多个起点、分支、环使用 `slot_index/node_id/edge_id` 确定性决胜；重复边、反向边、断链有明确规则。
- 拖动卡片只保存坐标，**不重排行程、不重算路线**。「适应」也只改缩放和平移；「一键整理」则按最新行程重建节点、停留覆盖和连线，有待应用建议时执行「一键修改」。
- 「添加卡片」已加入 `CANVAS_ONLY_BTNS`，地图页隐藏、画板页显示；新增画板专属按钮应使用同一集合。
- 开始时间、超时建议、地图编号均按连线顺序；新行程没有边时才按 `day/slot_index` 创建初始边。
- 连线目标命中使用节点真实 `getBoundingClientRect()`，不要退回手工换算坐标，以免动画/自动布局后误判。
- 时间框保持绝对定位，使用 `path.getPointAtLength(path.getTotalLength()/2)` 跟随实际曲线中点；通用控件样式不得把它改回相对定位。
- 新连线在目标入口 44 屏幕像素内吸附至真实入口圆心，仍保留拖到卡片任意位置连接的旧操作；已有连线使用独立宽命中路径，节点层空白处必须让指针穿透。
- 游荡和脚印动画只改视觉偏移，不保存、不改变顺序、不触发路线请求。

## 6. 最终视觉与交互规范

### 通用控件

文件：`web/static/controls.css`、`web/static/controls.js`

- 立体纸片按钮；真实原生控件盒参与布局，可见面内缩，避免扩大命中区后与相邻控件重叠。
- 支持悬停、按下、Q 弹回弹、键盘焦点、禁用、触屏和 `prefers-reduced-motion`。
- 主按钮黄色已柔化为淡奶黄色 `#f3e8b5`。
- “生成行程/添加素材”旧高优先级鲜黄底已专门覆盖为透明，不要恢复旧 `#ffe315` 背景。
- Leaflet 缩放和“显示全部地点”等控件也包含立体与命中反馈。

### 主卡片与装饰

文件：`web/static/animal.js`、`web/static/animal.css`

- 用户明确要求**内容图为主，不要大头动物造型**。
- 图片高度约 198px；边框与图片之间无白色隔离带，背景透明。
- 装饰按卡片 ID 稳定分为两类：猫爪卡片只用白色边框、浅粉色爪印；鹿角卡片使用深绿色边框，左右上角各一只棕色 SVG 鹿角。刷新不随机变化。
- 猫爪 32×32px，`top/right: -10px`，保持 45° 倾斜，无尖锐指甲；轻踏动画不改变位置或角度。鹿角已缩小 20%，为 43×48px，位于左右上角。
- 猫爪无独立背景/边框，使用圆润高光和底部阴影形成轻 3D；白色边框完整连续并位于爪印下方，不再使用局部 mask 断边。
- **边框只包围主图**，已移到 `.animal-photo::before`；展开后不得延伸包裹子卡片。从画板移除红叉位于主图右下角，不与装饰重叠。
- 子卡片无描边、无折角裁剪，圆角 12px，使用分层立体阴影。
- 卡片详情悬停或键盘聚焦时，`FlowCanvas` 将详情克隆为 `body` 直挂的固定定位浮层，`z-index: 3000`，盖过相邻卡片、图片、交通标签和连线；移入保持、移出关闭，平移/缩放/重绘时关闭。卡片内部层级仅作无脚本回退，不改变行程顺序。主卡片详情新增“口碑”行，悬浮或聚焦打开 3100 层级的口碑面板，移入保持、关闭详情时同步清理；悬浮只读缓存，点击分析才搜索。

### 子卡片与动画

- 手风琴位于主图下方，高度随内容动态变化；`ResizeObserver` 和动画帧更新连线。
- 子卡片支持游玩项目、菜品、套餐、通用类型，可新增、编辑、删除并持久化。
- 展开状态支持刷新恢复、撤销/重做；展开或保存后 `revealNode` 将完整卡片和收起按钮移回视野。
- 卡片小范围游荡、动态距离和半透明线保留；脚印只做轻微踏步动画，不再有眨眼/摇尾。

### 侧栏与文字

- 历史对话、地点卡片库、计划和对话条目的文字已统一对齐。
- 计划名和对话标题最多两行显示，完整标题放在悬浮 `title` 中。
- 新对话首次发送消息时自动生成简短标题，`storage.conversation_title` 统一限制为 18 个字符；前端发送后刷新对话列表。
- “0个地点 · 0条无地点体验”统计框独占一行但按内容收短，框内文字水平、垂直居中；素材条目和“对话规划”入口保留足够内侧留白。
- 顶部计划名增加左右留白并居中；展开的分析设置按内容收短，“综合两者”选中态只保留下划线，不铺绿色底；依据抽屉中的“排序依据”折叠入口也按内容收短。

## 7. 数据与接口

- `Conversation.intake_state`：v3 JSON 保存 `pending/confirmed`、`awaiting_confirmation`、`semantic_source`、历次原文、合并意图、`field_sources`、可选 `budget_conflict` 及当前 `pending_choices`；偏好含餐饮类型与区间、酒店品牌/星级/每晚区间及 `activity_ratio_source=explicit/qualitative/assistant_default`。旧库通过增量列兼容，旧状态缺来源时按历史值处理。
- `Plan.party_size/travel_mates` 可空；旧行保持原值。`DayWindow.lodging_only/end_after_lunch/end_after_dinner` 存在 `day_windows` JSON 内，不需要改表。已应用消息新增 `previous_plan` JSON 快照，旧消息恢复时回退到已确认 intake。
- `CardChild`：新增子卡片表，旧数据库通过新增表兼容，无需改写旧卡片。
- `CanvasNodeView`：独立保存节点展开状态；删除节点不删子卡片，删除计划会清理。
- 子卡片：
  - `GET /api/plans/{plan_id}/card-children`
  - `POST /api/cards/{card_id}/children`
  - `PATCH /api/children/{child_id}`
  - `DELETE /api/children/{child_id}`
- 展开状态：`PUT /api/canvas/nodes/{node_id}/children-state`
- 手工子卡片允许空来源；提供的来源必须为 HTTP/HTTPS，不生成虚假来源链接。

### 自动配图

- 无需新增图片 API。`server/card_images.py` 读取同一高德 POI 的照片，限制 8 MiB、最多 2 个并发，经 Pillow 校验后缓存为 `data/media/cards/*.webp`。
- 搜索只保存照片链接；草案应用、加入画板、聊天生成和局部添点时才下载选中项。失败不影响行程，保留占位图。
- 旧卡片在读取列表时按 `CardInterest.poi_id` 补图；失败在本次进程内去重，重启后可重试。没有 POI ID 的手工卡片不猜测图片。
- `main.MEDIA_DIR` 与 `card_images.MEDIA_DIR` 必须保持同源；隔离浏览器夹具把二者指向临时目录，不触碰用户媒体。

## 8. 关键文件索引

- 设计：`docs/ANIMAL_CANVAS_DESIGN.md`
- 使用：`docs/USAGE.md`
- 开发：`docs/DEVELOPMENT.md`
- 变更：`CHANGELOG.md`
- 控件：`web/static/controls.css`、`web/static/controls.js`
- 卡片：`web/static/animal.js`、`web/static/animal.css`、`web/static/canvas.js`
- 前端状态：`web/static/app.js`
- 顺序：`server/canvas_order.py`
- 子卡片：`server/storage.py`、`server/schemas.py`、`server/main.py`、`tests/test_card_children.py`
- 自动配图：`server/card_images.py`、`tests/test_card_images.py`
- 聊天版本与预算：`server/conversation_actions.py`、`server/itinerary_versions.py`、`server/budgeting.py`、`server/travel_bases.py`、`server/itinerary_quality.py`、`tests/test_conversation_recovery.py`、`tests/test_seven_repairs.py`
- 首次确认、语义录入与恢复：`server/planning_intake.py`、`server/intake_semantics.py`、`server/intent_provenance.py`、`server/planning_rules.py`、`server/planner.py`、`server/assembler.py`、`tests/test_intake_semantics.py`、`tests/test_conversation_safety.py`
- 自动补搜与失败修复：`server/candidates.py`、`server/searcher.py`、`server/orchestrator.py`、`tests/test_generation_repairs.py`、`tools/test_generation_repairs_browser.cjs`
- DeepSeek 多层决策与负反馈：`server/deepseek_decisions.py`、`server/intake_semantics.py`、`server/scheduler.py`、`server/travel_bases.py`、`tests/test_deepseek_preference_decisions.py`、`tools/test_preference_decisions_browser.cjs`、`tools/verify_preference_decisions_live.py`
- 一日游组合：`server/day_composer.py`、`server/conversation_actions.py`、`server/itinerary_quality.py`、`docs/DAY_COMPOSITION_DESIGN.md`、`tests/test_day_composition.py`、`tools/test_day_composition_browser.cjs`、`tools/verify_day_composition_live.py`
- 候选与排程：`server/candidates.py`、`server/scheduler.py`、`tests/test_candidates.py`
- 出片打卡：`server/photo_spots.py`、`server/photo_api.py`、`web/static/photo.js`、`tests/test_photo.py`
- 口碑：`server/reputation.py`、`server/reputation_api.py`、`web/static/reputation.js`、`tests/test_reputation.py`、`docs/METHOD.md`
- 分享链接：`server/share_links.py`、`server/share_api.py`、`tests/test_share_links.py`
- Commons 配图：`server/photo_sources.py`、`server/card_images.py`、`tests/test_photo_sources.py`
- 整合适配：`docs/BRANCH_INTEGRATION_DESIGN.md`、`docs/讲课版-方法清单.md`
- DeepSeek：`server/llm.py`、`server/intake_semantics.py`、`server/inspiration_qwen.py`
- 图形配置：`tools/configure_gui.py`、`configure-deepseek.bat`
- 浏览器验收：`tools/test_inspiration_browser.cjs`、`tools/test_planning_browser.cjs`、`tools/test_features_browser.cjs`、`tools/test_conversation_safety_browser.cjs`、`tools/test_intake_semantics_browser.cjs`、`tools/test_generation_repairs_browser.cjs`、`tools/test_preference_decisions_browser.cjs`；隔离夹具为 `tools/inspiration_browser_server.py`
- DeepSeek 会话修复：`tools/reconcile_intake_deepseek.py`（默认只读，显式 `--apply` 才备份并写单会话）
- 真实隔离验收：`tools/verify_planning_live.py`（原海南场景）和 `tools/verify_preference_decisions_live.py`（最新偏好与负反馈场景）；使用本机真实配置，数据库、Chroma、媒体和候选缓存均进入临时目录，并核对原始库行数不变

## 9. 验证状态与命令

当前通过：

- **363 项 Python 测试 + 62 个子测试**，含一日游组合、真实预览确认、锚点路线和超时门禁，新建卡片自动搜索、主景点排序、POI 重新核验与手动降级，以及 DeepSeek 待选项、字段级默认、检索/基地/复核、酒店与玩法资格、餐饮覆盖、空槽、负反馈极性，和既有博查、口碑、同城补搜、预算冲突、真实十条对话、范围冻结、旧版恢复、海南硬约束、机位、分享链接、Commons 测试。
- `tools/review_static.py`：**0 错误**；`tools/test_canvas_reset.py`：通过。
- 隔离 Playwright 原有全流程：`1440×900`、`1024×768`、`390×844`，零 JavaScript 页面错误；覆盖灵感、配图、子卡片、连线、浮层和移动端。
- 新增 `tools/test_planning_browser.cjs`：真实控件下未确认 0 卡片，确认后 11 张演示卡，首日仅住宿、末日仅上午景点+午餐，人数和同行关系为空，手工时间窗编辑后约束保留，零 JavaScript 页面错误。
- `tools/test_features_browser.cjs`：连续输入只触发一次地点搜索，选择太子湾公园后免链接建卡并核验来源、坐标和停留；第三页签自动导入 2 个机位，分享文本与索引共导入 4 篇素材，口碑双五星共 10 颗星及原依据；主卡片“口碑”悬浮一次缓存 GET、零搜索 POST、两层联动和重复悬停去重，桌面和移动端均零 JavaScript 页面错误。
- 新增 `tools/test_conversation_safety_browser.cjs`：真实控件完成确认按钮、继续补充、偏好不漂移、抱怨只读及历史恢复预览确认，恢复到 5 张卡，零 JavaScript 页面错误。
- 新增 `tools/test_intake_semantics_browser.cjs`：每晚预算与总预算分离、定性玩法比例、预算冲突禁生成、明确更正后免重填生成 5 张卡，零 JavaScript 页面错误。
- 新增 `tools/test_generation_repairs_browser.cjs`：海口/三亚候选错配经自动修复生成 9 张全海口卡片，首日仅住宿且末日晚餐齐全；持续失败和继续修复均展示 0 张试排卡，不反问已知天数或可选人数，零 JavaScript 页面错误。
- `tools/test_preference_decisions_browser.cjs`：餐饮待选时 0 卡片且禁用确认，选择后生成 5 张含合格酒店和游乐点的卡片；抱怨后画板不变且未学成正向历史文化，零 JavaScript 页面错误。
- 新增第八套 `tools/test_day_composition_browser.cjs`：原始杭州一句话直接生成 5 张常规预览卡、1 个锚点和 6 段路线，确认前 3 个无序节点不变；聊天“确认”后 5 节点、4 连线、6 路线，地图双锚点共 7 个点位，旧确认按钮消失，零 JavaScript 页面错误。
- `tools/verify_preference_decisions_live.py`：真实 DeepSeek/高德隔离验收 16 项检查全过，含实际餐饮覆盖与负反馈事实表达，原始数据库行数不变。
- 旧数据库只读副本通过增量列迁移及重复初始化；真实 `data/travel.db` 的 plans/conversations/messages/cards/routecards/canvasnodes/canvasedges/behavior_events 行数在真实验收前后完全一致。
- `tools/verify_planning_live.py` 真实海南隔离验收 13 项检查全过：9 张卡、5 条路线、20.0 公里/212 分钟；硬约束与餐饮半径合规，第 2 天两处餐饮缺失明确保留。
- 覆盖按钮边缘命中/回弹/重叠、子卡片 CRUD/动态增高/刷新持久化、撤销重做、连线顺序、拖动不重算路线、游荡零网络写入，以及 POI 照片下载、WebP 缓存和卡片实际显示。
- 测试夹具强制 `MOCK_MODE=true`，避免真实 `.env` 污染隔离测试；SQLite、卡片媒体、路线媒体、Chroma 均指向临时目录。真实验收使用单独脚本，不向原始数据库写入。
- 当前组员源码交接包为 `D:\proj\travel_assistant\travel_assistant_v1.8.0_20261202.zip`，共 **185 个文件**，包内唯一顶层目录为 `travel_assistant_v1.8.0_20261202/`，内容为 v1.8.0。压缩包不含 `.env`、真实数据库、Chroma、媒体缓存、日志、模型、虚拟环境或 `node_modules`；收件人首次启动时通过图形界面填写自己的模型、高德和可选博查配置。
- 当前包已检查 ZIP 完整性、单目录结构、敏感文件及密钥样式文本，均未发现异常。解压副本通过 **363 项 Python 测试 + 62 个子测试**、静态检查和画板重置；无 `.env` 实际启动成功，OpenAPI 版本 1.8.0、首页正常、可创建计划和卡片，首次聊天进入 intake。
- 历史包 `D:\proj\travel_assistant_20261202.zip` 仍为 v1.6.5，含 175 个文件，验证记录保留在 `CHANGELOG.md`。数据版仍按第 0 节说明单独提供，不与源码包混用。

复跑：

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe tools\review_static.py
.\.venv\Scripts\python.exe tools\test_canvas_reset.py
$env:PLAYWRIGHT_CHANNEL="msedge"
node tools/test_inspiration_browser.cjs
node tools/test_planning_browser.cjs
node tools/test_features_browser.cjs
node tools/test_conversation_safety_browser.cjs
node tools/test_intake_semantics_browser.cjs
node tools/test_generation_repairs_browser.cjs
node tools/test_preference_decisions_browser.cjs
node tools/test_day_composition_browser.cjs
# 可选：会调用真实 DeepSeek/高德，所有行程写入均在临时目录
.\.venv\Scripts\python.exe tools\verify_planning_live.py
.\.venv\Scripts\python.exe tools\verify_preference_decisions_live.py
.\.venv\Scripts\python.exe tools\verify_day_composition_live.py
.\.venv\Scripts\python.exe tools\verify_day_composition_live.py --extend-window
# 生成当前源码交接包（项目目录内、单一顶层目录）
.\.venv\Scripts\python.exe tools\make_release.py travel_assistant_v1.8.0_20261202.zip --no-models --no-data --root-folder
```

## 10. 已知事项与后续建议

- `pytest` 仍有 6 条 FastAPI `on_event` 弃用警告，不影响通过；不要在本任务中顺手改架构。
- 画像事件已改为 `created_at + SQLite rowid` 稳定回放，旧的随机 ID 排序问题已关闭。
- 项目群 `kb_check.py` 仍只报告既有 `string`、`temp` 无条目，与 travel_assistant 无关。
- 测试截图和 `work/`、`.pytest_cache` 已清理；`node_modules/` 保留用于浏览器回归。
- 本轮隔离验收服务均已停止，无新增后台任务；本机既有 `5045` 服务需重启后才会加载 v1.8.0。
- 第 0 节七项对话待办、第二轮语义录入、第三轮候选自动修复及最新 `conv_df3288d21ff5` 的餐饮确认、酒店/玩法和负反馈问题均已实现并固定回归；真实历史计划仍未被改写。此前 `conv_7edae6f4fcf9` 如仍需继续，其预算应由用户在 1.5 万与 600 之间明确选择，冲突未解前不得生成；`conv_dc2994704bbe` 的实现问题已在 v1.6.2 关闭。视觉方面保持现有内容图、控件和坐标排序合同。
- 若继续课程算法对比，可再配置独立 1024 维向量服务，对“语义聚类 vs 标签降级聚类”做同素材对照。
- 真实 API 已做核心请求验证；真实长篇攻略、复杂截图、完整真实行程生成质量仍可继续验收。
