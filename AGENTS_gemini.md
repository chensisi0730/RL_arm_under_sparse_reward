# BMIRobot 强化学习工程架构分析报告

本报告针对 `RL_arm_under_sparse_reward` 项目进行深度解析，涵盖技术栈、核心算法、环境设计及未来演进路径。

## 1. 整体工程架构与技术栈

### 1.1 技术栈 (Technology Stack)
*   **编程语言**: Python 3
*   **深度学习框架**: PyTorch (用于神经网络构建、反向传播及张量计算)
*   **仿真引擎**: PyBullet (提供高保真物理仿真、机器人运动学及 GUI 渲染)
*   **强化学习框架**: 基于 OpenAI Gym 标准自定义环境，结合 DDPG + HER 算法
*   **机器人模型**: BMIRobot (通过 URDF 描述文件加载)

### 1.2 核心模块 (Core Modules)
*   `train.py`: 训练主入口，管理 Epochs 和评价逻辑。
*   `ddpg_agent.py`: DDPG 算法核心实现，包括 Actor/Critic 更新及经验回放管理。
*   `her.py`: 结合 Hindsight Experience Replay (HER)，解决稀疏奖励下的学习困难。
*   `bmirobot_env/`: 核心仿真环境封装，定义了状态转换、奖励计算及机器人控制接口。
*   `replay_buffer.py`: 扩展的经验回放区，支持 HER 采样策略。

---

## 2. 重点技术分析

### 2.1 观测空间 (Observation Space)
环境采用多维连续状态向量，主要包含以下维度：
*   **机械臂状态 (Proprioception)**: 末端执行器 (End-effector) 的 3D 位置、欧拉角姿态、线速度及角速度。
*   **物体状态 (Object State)**: 待操作物体（如方块）的 3D 位置、欧拉角姿态、线速度及角速度。
*   **相对关系**: 物体相对于夹持器的相对位置 (`relative_pos`)。
*   **目标信息 (Goal-conditioned)**: `achieved_goal` (当前物体位置) 与 `desired_goal` (目标位置)。

### 2.2 奖励函数 (Reward Function)
*   **稀疏奖励 (Sparse Reward)**: 项目默认采用。若 `distance(achieved, desired) > threshold` 则奖励为 `-1`，否则为 `0`。
*   **密集奖励 (Dense Reward)**: 可选。奖励为负的欧氏距离 `-distance`。
*   **评价指标**: 以 `is_success` (距离是否小于阈值) 作为任务完成的最终判据。

### 2.3 强化学习 (Reinforcement Learning)
*   **算法**: DDPG (Deep Deterministic Policy Gradient)，适用于连续动作空间。
*   **策略**: 使用 `future` 采样策略的 HER，通过事后重新标记目标，让失败的尝试也产生学习信号。
*   **探索机制**: 结合高斯噪声 (Gaussian Noise) 和随机动作采样。

### 2.4 模仿学习 (Imitation Learning)
*   **实现方式**: 专家数据注入 (Demo Injection)。
*   **流程**: 通过 `get_demo_data_*.py` 采集成功样本存为 `.npz` 文件，在训练开始前通过 `_init_demo_buffer` 加载到 Replay Buffer 中。
*   **作用**: 解决纯 RL 在复杂稀疏任务中初始探索效率低的问题。

---

## 3. 实现路径规划

### 3.1 世界模型 (World Model) 实现路径
目前系统依赖于显式物理引擎。引入世界模型的路径如下：
1.  **特征编码 (Representation)**: 使用 VAE 或 MAE 将高维观测（如深度图/点云）编码为隐变量。
2.  **动力学建模 (Dynamics)**: 实现 RSSM (Recurrent State-Space Model)，学习 `s_t, a_t -> s_{t+1}` 的转换。
3.  **想象训练 (Imagination)**: 在隐空间中进行“梦境”训练，减少对物理仿真器的调用。

### 3.2 VLA (Vision-Language-Action) 实现路径
目前动作为直接坐标控制。引入 VLA 的路径如下：
1.  **视觉输入**: 在 PyBullet 中添加虚拟摄像头，获取 RGB/Depth 图像。
2.  **语言编码**: 引入轻量级 LLM (如 CLIP 或 BERT) 编码自然语言指令（如 "Pick up the red cube"）。
3.  **融合网络**: 使用 Transformer 架构作为 Policy 网络，融合视觉特征、语言 Embedding 和机器人位姿，输出动作序列。

---

## 4. 数据、训练与部署流程

### 4.1 数据采集 (Data Collection)
*   运行 `get_demo_data_pick/push.py`，通过启发式控制或人工介入收集成功轨迹。
*   数据格式: 包含 `obs`, `acs`, `ag`, `g` 的 `.npz` 压缩包。

### 4.2 仿真训练 (Training)
*   环境实例化: 加载 `bmirobot_env` 中的任务场景。
*   训练循环: 执行 `ddpg_agent.learn()`，通过 `n_epochs` 迭代，每周期更新 Normalizer 和神经网络。
*   验证: 定期在独立 Rollouts 中测试成功率，并保存 `.pt` 模型文件。

### 4.3 部署 (Deployment)
*   使用 `demo_push.py` 加载训练好的 Actor 网络权重。
*   在 PyBullet 仿真环境中实时推理并控制机器人完成指定任务。
*   若需实机部署，需编写对应的驱动接口以替换 `bmirobot.py` 中的仿真控制 API。
