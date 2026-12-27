# 基于强化学习的网络负载均衡与流量调度

当多条路径的跳数相同，排队时间却相差很大时，如何为一条新流选择转发路径？本项目用 Python 构建数据中心网络仿真环境，在相同的业务流上比较 **Double DQN + Dueling 网络**与 9 种路由策略。

[快速复评](#快速复评) · [网络与算法](#网络与算法) · [实验结果](#实验结果) · [复现实验](#复现实验) · [项目文件](#项目文件)

在 k=4 的 Fat-Tree 上，DQN 的平均端到端时延为 **302.50 ms**，比最短路径低 **36.43%**，比 ECMP 低 **5.54%**。本次平均时延最低的是优先考虑截止时间的 LatencyDeadline（275.39 ms），比 DQN 低 27.11 ms。

![10 种策略的平均端到端时延及截止时间违约率，绿色为 DQN](benchmark/figures/comparison.png)

## 快速复评

仓库附带 3 个随机种子的推理权重。**无需重新训练、下载数据集或配置 GPU**，即可用模拟器重新生成评估流量，逐个种子核对结果。以下命令均在包含本文件的项目根目录执行。

**Windows（CMD 或 PowerShell）**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_benchmark.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_benchmark.py
```

使用 Python 3.10 或更高版本。正式实验环境为 Windows 10、Python 3.14.6、NumPy 2.5.1、PyTorch 2.11.0+cu128、Matplotlib 3.11.1，模型运行在 CPU 上。复评脚本读取[实验快照](benchmark/run_metadata.json)而非当前工作配置，不会覆盖数据。

```text
DQN: 302.50 +/- 6.66 ms  miss=15.47%
PASS: 6 metrics matched for each of 3 seeds.
```

复评会检查权重文件，并核对平均时延、违约率、流丢弃率、大象流和老鼠流的平均时延、可控排队时延。若结果超出容差，脚本会列出对应的种子、指标、复评值和原始值，并以非零状态退出。

## 网络与算法

![Fat-Tree 分层拓扑：两台网关、四台核心交换机、八台汇聚交换机、八台接入交换机和十六台主机](benchmark/figures/topology.png)

图中绿色路径从 H1 经 E1、A1、C1、A7、E8 到达 H16。其他候选路径可以绕开繁忙的汇聚或核心链路，但仍需经过两端主机的接入链路。训练时，奖励对可通过选路改变的排队开销单独计分；评估时，端到端时延仍包含整条路径的开销。

| 环节 | 实现 |
| :--- | :--- |
| 待调度流 | 优先处理距截止时间最近的流。智能体只决定路径，不改变流的调度顺序。 |
| 状态 | 58 维：10 维流与队列特征、8 维全局状态、8 维链路负载摘要、4 组各 8 维的候选路径预测特征，含相对代价。 |
| 动作 | 在最多 4 条不同的候选路径中选 1 条。候选集包括最短路、备用路和可用的绕行路。 |
| 动作掩码 | 优先开放存在且满足准入条件的路径；若全部超限，则退回到已有路径，由环境判定是否丢弃。 |
| 奖励 | 取加权代价的负值，综合考虑可控时延、队列负载、额外跳数、截止时间超限、不可行路径及预测骨干负载不均衡。 |
| 模型更新 | Double DQN 用在线网络选动作、目标网络估值；Dueling 分离状态价值与动作优势。经验回放保留下一状态的动作掩码。 |

仿真器按流建模，不逐包模拟 TCP。主机之间的业务为东西向流量，主机与网关之间的业务为南北向流量；这与按数据量区分的大象流、老鼠流是两个不同维度。代码也支持 Leaf-Spine，**下列数据仅来自 Fat-Tree**。

## 实验结果

所有策略在同一根种子下复用相同的评估业务流。训练和评估使用不同的随机序列。每种策略在 42、43、44 三个种子下各评估 40 回合，每回合 160 次决策，合计 **19,200 次选路**。各项指标先按种子计算，再跨种子取均值；± 表示种子间样本标准差，P95 为各个种子的第 95 百分位数的均值。

### 总体性能

| 策略 | 选路依据 | 平均时延 ± 标准差（ms） | P95（ms） | 违约率 | 可控排队时延（ms） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| LatencyDeadline | 先避免超时，再比较时延 | 275.39 ± 4.46 | 1019.00 | 14.40% | 6.22 |
| TrafficEngineered | 按流类别加权时延、负载与跳数 | 275.44 ± 4.33 | 1020.85 | 14.40% | 6.27 |
| OracleGreedy | 最小化仿真器预测的单步代价 | 275.45 ± 4.45 | 1019.85 | 14.40% | 6.28 |
| CapacityAware | 最大化可控链路剩余容量比 | 275.78 ± 4.21 | 1021.20 | 14.43% | 6.61 |
| LeastLoaded | 最小化可控链路的最大负载比 | 275.78 ± 4.21 | 1021.20 | 14.43% | 6.61 |
| **DQN** | **学习候选路径的长期价值** | **302.50 ± 6.66** | **1174.93** | **15.47%** | **33.19** |
| ECMP | 按流编号在等跳数最短路间分配 | 320.24 ± 4.42 | 1165.57 | 19.17% | 51.08 |
| FlowAware | 按流类别和方向切换规则 | 324.25 ± 6.69 | 1097.36 | 22.43% | 55.08 |
| Random | 从掩码允许的动作中随机选择 | 344.94 ± 6.31 | 1263.68 | 21.46% | 75.43 |
| ShortestPath | 优先最小传播时延，再比较跳数 | 475.87 ± 6.07 | 1707.89 | 31.30% | 206.71 |

**时延差异主要来自排队。** 与最短路径相比，DQN 的可控排队时延从 206.71 ms 降至 33.19 ms，而两者的平均调度等待时间均为 103.21 ms。与 ECMP 相比，DQN 的平均时延较低，但总体 P95 略高，说明平均值与尾部表现需要分别考察。

**指标口径。** 端到端时延为调度等待、传播、瓶颈链路序列化及逐跳排队时延之和。预测时延超过流的截止时间即记为违约。本次所有策略的流丢弃率均为 0，不代表所有流都按时完成。链路负载按队列数据量与窗口内标称传输容量的比值计算，不等于端口实测速率。OracleGreedy 是单步贪心参照，不是全局最优解。

[逐种子结果（30 条）](benchmark/metrics_by_seed.csv) · [完整汇总（10 种策略）](benchmark/summary.csv)

### 大象流与老鼠流

| DQN 评估结果 | 决策流数占比 | 平均时延（ms） | P95（ms） | P99（ms） | 违约率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 老鼠流 | 70.06% | 98.46 | 363.93 | 609.42 | 19.74% |
| 大象流 | 29.94% | 780.07 | 1797.10 | 2461.14 | 5.48% |

老鼠流的截止时间为 30–300 ms，比大象流的 800–3000 ms 更紧。尽管老鼠流平均时延较低，仍有近五分之一的老鼠流超时。与 ECMP 相比，DQN 把老鼠流 P95 从 517.24 ms 降到 363.93 ms，但大象流 P95 从 1715.43 ms 升到 1797.10 ms。

![10 种策略在老鼠流与大象流上的均值和 P95](benchmark/figures/traffic_class_comparison.png)

### 训练过程与路径选择

每个种子独立训练 1200 回合。对比各自最初和最后 120 回合，跨种子的每步平均奖励从 −1.4390 升至 −0.9997，训练违约率从 20.97% 降至 16.26%。后期曲线仍有波动；训练统计与关闭探索后的评估结果分开报告。

![三个随机种子的平均奖励、Huber 损失和截止时间违约率及 30 回合移动平均](benchmark/figures/training_curve.png)

评估阶段，DQN 选择动作 0、1、2、3 的比例分别为 33.14%、38.11%、19.30%、9.45%。不同源宿对的候选路径集合不同，因此动作占比只反映候选索引的使用频率，不能直接用来衡量全网负载是否均衡。

![各策略选取四个候选路径索引的比例](benchmark/figures/action_distribution.png)

## 复现实验

以下命令使用已安装依赖的 Python。Windows 未激活虚拟环境时，可将命令中的 `python` 替换为 `.\.venv\Scripts\python.exe`。新实验写入 `results*` 目录，和仓库内的 `benchmark/` 分开。

### 测试与短训练

```bash
python -m unittest discover -s tests -v
python run_experiment.py --quick --episodes 45 --eval-episodes 3 --seeds 42 --output-dir results_quick
```

快速模式只使用第一个种子，每回合最多 24 步。45 回合共 1080 步，能跨过 1000 步的经验回放预热期。前 41 回合显示 `loss=0` 属于正常现象。短训练只验证程序能否完成训练、评估和出图，不用于论文结论。

### 完整训练与对比

```bash
python run_experiment.py --config config.json --episodes 1200 --eval-episodes 40 --seeds 42 43 44 --output-dir results
python analyze_results.py --results-dir results
python plot_benchmark.py --results-dir results
```

第一条命令训练 3 个独立模型，共 3600 回合，并在同一评估流程中运行全部 10 种策略。第二条生成 `thesis_results.md` 和 `improvement_vs_baselines.csv`。第三条在 `results/figures/` 生成与本页同版式的 5 张图。若需保存首个种子的 DQN 评估轨迹，可在训练命令末尾添加 `--trace`。

仅复跑 9 种对比策略，或直接用已收录的 CSV 重绘图表，无需训练：

```bash
python run_baselines.py --config config.json --episodes 40 --seeds 42 43 44 --output-dir results_baselines
python plot_benchmark.py --results-dir benchmark --output-dir results_figures
```

### 主要参数

| 参数 | 正式实验设置 |
| :--- | :--- |
| 拓扑与容量 | Fat-Tree，k=4；普通链路 1000 Mbps，网关链路 2000 Mbps |
| 流量到达 | 每个时间片 100 ms，泊松到达均值 0.7 条流，初始 2 条，待调度队列上限 80 条 |
| 链路队列 | 服务效率 0.92，负载归一化窗口 2000 ms，准入负载比阈值 4.0 |
| 大象流 | 生成概率 30%，20–80 MB，东西向概率 85% |
| 老鼠流 | 生成概率 70%，0.05–2 MB，东西向概率 40% |
| 神经网络 | 隐藏层 256 / 256 / 128，ReLU，Adam，学习率 0.0002，折扣因子 0.97 |
| 训练 | 批量 128，回放容量 100000，目标网络软更新系数 0.005，梯度裁剪 5 |
| 探索 | ε 从 1.0 在 50000 步内线性降至 0.05；评估时 ε=0 |

如需研究 Leaf-Spine，请复制 [config.json](config.json)，将副本中的 `topology` 改为 `leaf_spine`，通过 `--config` 指定副本并更换输出目录。改变拓扑后应重新训练和评估。绘制中文图表需要本机有可用的中文字体，例如微软雅黑、黑体或 Noto Sans CJK SC。

## 项目文件

| 文件 | 用途 |
| :--- | :--- |
| [network_environment.py](network_environment.py) | 拓扑、流量生成、链路队列、路径枚举、状态与奖励 |
| [dqn_agent.py](dqn_agent.py) · [baselines.py](baselines.py) | 学习算法、动作掩码、经验回放与 9 种对照策略 |
| [run_experiment.py](run_experiment.py) · [run_baselines.py](run_baselines.py) | 完整实验与独立基线评估入口 |
| [experiment_utils.py](experiment_utils.py) | 种子派生、统一评估、指标聚合与基础绘图 |
| [analyze_results.py](analyze_results.py) · [plot_benchmark.py](plot_benchmark.py) | 对比表、相对改进率和本页图表 |
| [verify_benchmark.py](verify_benchmark.py) · [推理权重](benchmark/weights/) | 不重新训练，复核 DQN 结果。仅保存在线网络权重，不含优化器和回放缓存。 |
| [benchmark/](benchmark/) | 正式实验的配置快照、源码校验值、[3600 条训练记录](benchmark/training_history.csv)、评估数据及图表 |
| [tests/](tests/) · [requirements.txt](requirements.txt) | 单元测试与运行依赖 |
