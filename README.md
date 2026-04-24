# abm_bdi_llm_marriage

用于模拟“生成式人工智能冲击下青年群体婚育模式变迁”的 Python 平台（ABM + BDI + DeepSeek LLM）。

## 1. 研究目标
本项目构建一个可运行、可扩展、可复现实验系统，分析 AI 扩散如何通过劳动处境重塑，间接影响青年婚恋搜索、恋爱形成、婚姻转化与生育决策，并在群体层面涌现婚育指标变化。

## 2. 模型总体逻辑
AI 情景 → 个体 AI 暴露 → 岗位任务/门槛/技能更新/管理方式变化 →
三类机制变量（就业稳定压力、职业预期不确定、关系时间压缩）→ BDI 更新 → LLM 主观评价 → ABM 概率行为执行 → 群体婚育结果。

## 3. ABM / BDI / LLM 分工
- **ABM**：世界如何运转（相遇结构、配对、关系转换、生育事件、群体涌现）。
- **BDI**：智能体如何思考（beliefs、desires、intentions 及行为调节因子）。
- **LLM**：智能体如何解释处境（主观评价与意图建议，不直接执行行为）。

## 4. 三类新机制变量如何影响婚育
1. `employment_stability_pressure`：延迟稳定职业起点，推迟家庭经济基础形成。
2. `career_expectation_uncertainty`：增加长期承诺审慎性，抑制婚育承诺。
3. `relationship_time_compression`：压缩亲密关系维护与家庭建设时间，降低恋爱/结婚/生育概率。

## 5. 变量更新的理论理由
相较“收入焦虑、认知焦虑、时间挤压”，新机制更贴合生成式 AI 的结构性影响：
- 关注职业位置获取与稳定性，而非仅收入高低；
- 关注路径可预测性与规划能力，而非泛化心理焦虑；
- 关注平台化管理、远程协作、绩效监控对时间结构的重塑。

## 6. 安装
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 7. 配置 DeepSeek API Key
```bash
cp .env.example .env
# 编辑 .env
DEEPSEEK_API_KEY=...
```

## 8. 运行 no-llm 模式（默认推荐）
```bash
python run_experiment.py --no-llm --population-size 500 --years 30 --replications 5 --plot
```

## 9. 运行 use-llm 模式
```bash
python run_experiment.py --use-llm --llm-sample-rate 0.05 --population-size 300 --years 20 --replications 2 --plot
```

特性：sample-rate、cache、fallback、strict JSON schema 校验、retry、timeout、调用日志统计。

## 10. 输出文件
- `outputs/scenario_results_long.csv`：情景×重复实验的长表结果。
- `outputs/scenario_results_summary.csv`：按情景汇总均值/标准差。
- `outputs/agent_snapshot_final.csv`：末期 agent 快照。
- `outputs/tick_metrics.csv`：逐 tick 指标。
- `outputs/figures/*.png`：比较图。

## 11. 主要参数
见 `ModelConfig`：
- 人口/时长：`population_size`, `years`, `ticks_per_year`, `replications`, `seed`
- 匹配参数：`delta_school_meeting`, `beta_commitment`, 年龄压力参数
- LLM 参数：`use_llm`, `llm_sample_rate`, `llm_refresh_interval`, `llm_model`, `llm_timeout`, `llm_weight`

## 12. 如何扩展
- 引入同性/多元关系市场；
- 将职业类型细分为行业任务网络；
- 增加政策模块（育儿补贴、住房支持、工时监管）；
- 将 LLM 改为多模型对比并进行校准。

## 13. 论文描述建议
可写作“一个将宏观情景冲击（AI）、中观市场过程（ABM）与微观认知决策（BDI+LLM）结合的多层机制模拟框架”，并强调：
1) LLM 不直接决定行为；2) 婚育结果是群体涌现；3) 三类机制变量是劳动结构变化到家庭行为变化的中介通道。

## 14. 理论约束落实
- 未将 AI 简化为“收入焦虑”；
- 就业稳定压力强调“职业起点与稳定性”；
- 职业预期不确定强调“路径可预测性下降”；
- 时间压缩强调“平台管理+远程协作+绩效监控”的时间结构效应。
