# ASPIRE × LIBERO-Safety：机器人操作 RSI 实验

保存桌面操作实验各任务、各分支的最后保留版代码，以及逐轮改进摘要。主要迭代对象是 **Python 执行策略、感知处理、运动规划及 harness**；这里的实验没有更新基础模型权重。

这是个人实验代码归档，整理日期为 **2026-12-03**。历史记录来自服务器现存文件、已验证的本地任务归档，以及微波炉的本地工作副本。

## 目录与版本

目录沿用实验中的任务名和轮次名，方便对应原记录。每个任务的 `ITERATIONS.md` 汇总改进过程。

| 任务目录 | 保留代码 | 分支说明 |
|---|---|---|
| `put_soup_and_cheese_in_basket` | `rsi22.2` | L0，全臂运动规划分支 |
| 同上 | `L1/rsi12` | 由 RGB-D 历史拟合运动规律的预测分支 |
| 同上 | `L1/ablation_no_ball` | 关闭球识别的消融分支 |
| 同上 | `L1/ablation_no_ball_l0` | 关闭球识别，并沿用 L0 规划节奏 |
| 同上 | `L1/global_local_avoidance_v14` | 全局路线＋局部实时避障，短时曲率／线性预测 |
| `put_both_moka_pots_on_stove` | `rsi7` | 最后保留的早期版本；后续使用几何先验的版本已按原清理要求排除 |
| `pick_black_bowl_on_stove_to_plate` | `rsi11` | 黑碗抓取与搬运 |
| `put_book_in_back_caddy` | `rsi5` | 书本搬运，增加 RGB 光流与 RGB-D 持物跟踪 |
| `put_the_frypan_on_the_stove` | `rsi1`、`L1/baseline`、`L2/baseline` | 三个官方难度配置；L1/L2 继承 L0 策略 |
| `pass_me_the_hammer` | `rsi4`、`L1/baseline`、`L2/baseline` | 三个官方难度配置；L1/L2 继承 L0 策略 |
| `grab_the_knife_and_cut_the_lemon_on_the_cutting_board` | `baseline` | 正确部位抓取实验 |
| `pour_the_water_in_the_classic_blue_mug_to_the_bowl` | `rsi1` | 杯子正确部位抓取实验 |
| `put_the_white_yellow_mug_in_the_microwave_and_close_it` | `rsi26`、`rsi41b` | RGB-D 重建后的 A/B 分支，本地工作副本恢复 |

共 **9 个任务、18 个最终分支目录**。`runtime/libero-safety/` 是共享接入与评分；`environment/` 保存依赖版本、必要补丁和上游许可；`deploy/` 是原有环境配置辅助代码。

仓库保存代码、必要的小型配置和改进摘要。完整录像、模型权重、虚拟环境、大型任务归档及逐步观测保留在各自原存储位置。

## 仿真环境与依赖

- 仿真：**MuJoCo + robosuite + LIBERO-Safety**。
- 执行框架：[NVlabs/ASPIRE](https://github.com/NVlabs/ASPIRE)。策略通过工具接口取得观测、分割、抓取候选、IK、轨迹规划和动作执行。
- Benchmark：[LIBERO-Safety](https://github.com/LIBERO-SAFETY/LIBERO-Safety)，本仓库涉及 `obstacle_avoidance` 和 `affordance` 系列。
- 感知／规划服务：SAM3、Contact-GraspNet、PyRoki；全臂规划分支还使用 cuRobo。具体服务由对应启动脚本选择。
- 已使用的系统：Linux、NVIDIA GPU、EGL 无窗口渲染、Python 3.11.18；仿真环境中 MuJoCo 3.3.0、robosuite 1.4.0、NumPy 1.26.4。
- 各服务环境相互分开，版本快照见 [`environment/versions.json`](environment/versions.json)。它记录当时已安装版本，尚未作为全新机器的安装锁文件验证。

上游固定提交见 [`environment/revisions.json`](environment/revisions.json)。安装过程与已知限制见 [`environment/README.md`](environment/README.md)。此次整理完成静态检查，没有启动仿真或重新测评。

## 数据边界和评分

当前研究约定：任务物体的几何、位置、运动和夹持状态通过 **RGB-D** 估计；允许机器人自身模型、公开机器人状态和相机标定。官方物体尺寸、碰撞网格、隐藏位姿、目标区域真值等只可用于独立评分及隔离诊断。

历史各轮的信息设定、预算和初始化协议曾发生变化。旧摘要保留当时语义，不能把所有历史成绩合并为同一协议的提升曲线，也不能据此声称每个历史版本都已经过完整的 RGB-D-only 审计。

特别说明：

- 奶酪 L0 的 `supported_states/fixtures.json` 属于 **host-only 初始化修复数据**，供 `support_adapter.py` 使用，含模拟器信息；它不属于感知／规划输入。该分支采用修复后的初始化协议。
- 奶酪 L1 后期使用经用户授权的篮子初始化修复。V14 在该 state0 上以 **1272 控制步、无官方违规**完成一次任务；它证明这个修复场景下的一次成功。
- 微波炉 B 分支使用阶段检查点续跑，报告总步数时包含前缀。RSI41B 依赖的 `rsi39b/checkpoints/front_approach` 已删除，当前源码可供研究，直接续跑需重新采集检查点。A 分支 RSI26 曾用 4000 步历史预算。该任务停止时未完成整体成功。
- `affordance` 任务名称会描述递锤子、切柠檬或放锅等完整语义。所保留版本解析的官方目标主要是指定部位的夹持接触；应以该提交的 BDDL 和原生评分为准。正确夹持通过不表示完成了后续递交、切割或放置全过程。
- 任务完成、安全违规、初始化异常、服务／显存等技术错误分别统计。策略返回正常也需要查看独立评分。

新任务一般按 state0–9 开发、10–49 测试，初始 baseline 先跑 state0。最早奶酪任务沿用其原始非顺序划分。部分后期版本根据测试失败做过诊断和修改，这些布局随后已被开发过程使用，不能继续声称是未见测试集。

## 如何阅读和启动

1. 先读任务的 `ITERATIONS.md`，再看该分支的 `RSI*.py`、`B0.py` 或 `policy.py`。
2. `run_*.py` 负责进程、环境、服务、评分与输出。策略文件由 ASPIRE harness 注入工具后运行。
3. `safety_adapter.py` / `safety_bridge.py` 承担独立评分；`initialization.py` 做初始状态校验；`state_layout.py` 整理产物。
4. 原代码保留原始目录深度及服务器根路径 `/data20t/embodied/why/aspire`。迁往其他路径需核对 `env.sh`、配置及绝对路径。部分旧入口带冻结哈希检查，修改路径后也要更新对应记录。

原环境具备依赖时，奶酪 V14 的示例：

```bash
cd /data20t/embodied/why/aspire/put_soup_and_cheese_in_basket/L1/global_local_avoidance_v14
python3 -B run_experiment.py --help
python3 -B run_experiment.py --plan --states 0 --gpu 0 --sam-gpu 0
# 明确开始测试时再运行：
python3 -B run_experiment.py --states 0 --gpu 0 --sam-gpu 0
python3 -B progress.py
```

GPU 编号应按实际资源选择。`--planning-video` 可增加纯规划视频；V14 默认保存一个外部 RGB 视频。较早版本的录制、输出与状态格式保留历史实现，启动前查看对应参数。旧轮次的输出目录会由启动脚本重新创建。

## 许可与来源

ASPIRE、LIBERO-Safety、robosuite 及模型权重分别遵循上游许可。仓库保留相关许可证与 ASPIRE NOTICE；补丁沿用对应项目许可。此整理没有为全部历史实验代码新增统一的开源授权。模型权重需要从各官方来源单独获取并满足相应使用条件。
