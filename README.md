# abm_bdi_llm_marriage

用于模拟“生成式人工智能冲击下青年群体婚育模式变迁”的 Python 平台（ABM + BDI + DeepSeek LLM），并新增**经验数据校准（demographic calibration）**模块。

## 1. 研究目标
构建可运行、可扩展、可复现实验系统，刻画 AI 冲击如何通过就业稳定性、职业预期和时间资源机制，间接影响青年婚育。

## 2. 模型总体逻辑
AI 情景 → 个体 AI 暴露/劳动结构变化 → 三机制变量 → BDI → LLM 主观评价（可选）→ 婚恋与生育行为 → 群体涌现。

## 3. ABM / BDI / LLM 分工
- **ABM**：世界如何运转（市场、相遇、事件、涌现）
- **BDI**：个体如何思考（信念/愿望/意图）
- **LLM**：个体如何解释处境（主观评价，不直接决定行为）

## 4. 三类机制变量
- `employment_stability_pressure`
- `career_expectation_uncertainty`
- `relationship_time_compression`

## 5. 为什么需要经验校准
不能随机均匀赋值年龄、婚姻状态、子女数，否则会破坏人口学分母口径并导致 TFR/初婚率失真。

## 6. 经验数据目录与模板
目录：`inputs/empirical/`。
已提供模板文件（可替换为真实数据）：
- `population_age_sex_edu.csv`
- `marital_status_by_age_sex_edu.csv`
- `first_marriage_rates.csv`
- `first_marriage_age_distribution.csv`
- `fertility_asfr.csv`
- `parity_distribution.csv`
- `proximate_determinants_fertility.csv`
- `life_table.csv`
- `mortality_rates_age_sex_year.csv`
- `labor_market_by_age_edu_occ.csv`
- `occupation_ai_exposure.csv`
- `income_distribution.csv`
- `assortative_mating_matrix.csv`

若缺失文件，`EmpiricalDataLoader` 会发出 warning 并自动生成 synthetic calibration data（仅演示，不代表真实估计）。

## 7. 初始化如何使用经验分布
`PopulationInitializer` 基于联合分布与条件分布初始化：
- 年龄×性别×教育联合抽样；
- 经验婚姻状态分布抽样；
- parity 分布赋值子女数；
- 职业条件分布抽样，职业决定 AI 暴露；
- 收入按条件分布（lognormal 或近似）抽样，并记录 `income_absolute`/`income_percentile`/`income_category`。

## 8. 人口学口径指标
通过 `event_log` + `exposure_log` 计算：
- ASFR = births / women person-years
- First marriage rate = first marriages / never-married person-years
- First birth rate = first births / childless women person-years
- TFR = sum(ASFR)
- mortality mx = deaths / person-years（并可近似 qx）

## 9. Bongaarts / Coale-McNeil / Mortality 模型
- `BongaartsFertilityCalibrator`：`Cm*Cc*Ca*Ci*Cp*TF` 计算目标 TFR，并可反推生育风险截距。
- `CoaleMcNeilMarriageModel`：拟合/采样初婚年龄分布。
- `MortalitySchedule`：优先 life table `qx`；可选 `LeeCarterMortalityModel`；高龄可用 `GompertzMakehamMortalityModel`。

## 10. period vs cohort
- **Period indicators**：按当期人年暴露计算（如 period ASFR/TFR）
- **Cohort indicators**：按队列生命周期经历计算（如 completed fertility）

输出：
- `outputs/period_metrics.csv`
- `outputs/cohort_metrics.csv`
- `outputs/event_log.csv`
- `outputs/exposure_log.csv`

## 11. 安装
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 12. 配置 DeepSeek
零配置（推荐，直接命令行传 key）：
```bash
python run_experiment.py --use-llm --api-key <YOUR_DEEPSEEK_API_KEY>
```

或使用 `.env`：
```bash
cp .env.example .env
DEEPSEEK_API_KEY=...
```

若日志出现 `LLM call failed, retrying: missing fields`，请升级到最新代码。当前版本会对不完整 JSON 自动补齐缺失字段并回退到启发式默认值，避免因字段缺失导致连续重试失败。

## 13. 运行示例
无 LLM：
```bash
python run_experiment.py --no-llm --population-size 500 --years 30 --replications 5 --plot
```

经验初始化+校准：
```bash
python run_experiment.py \
  --no-llm \
  --use-empirical-init \
  --empirical-data-dir inputs/empirical \
  --calibrate \
  --calibration-method random_search \
  --calibration-trials 100 \
  --replications 5 \
  --years 30 \
  --plot
```

## 14. 输出说明
- `scenario_results_long.csv`, `scenario_results_summary.csv`
- `agent_snapshot_final.csv`, `tick_metrics.csv`
- `event_log.csv`, `exposure_log.csv`
- `period_metrics.csv`, `cohort_metrics.csv`
- `outputs/calibration/*`（若启用校准）

## 15. synthetic 数据的含义和局限
synthetic calibration data 仅用于演示代码流程，遵循一般人口学结构规律，但不是任何地区或年份的真实估计结果。

## 16. 论文描述建议
可描述为“经验分布约束下的 ABM-BDI-LLM 人口学仿真框架”，强调：
1) 微观行为内生；2) 分母口径严格（人年风险集）；3) LLM 只提供主观评价变量。
