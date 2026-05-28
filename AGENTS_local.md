# RL_arm_under_sparse_reward 工程架构分析文档

## 一、项目概述

本项目是一个基于 **PyBullet 物理仿真** 的机械臂强化学习训练框架，专注于**稀疏奖励（Sparse Reward）** 场景下的机器人操作任务学习。项目实现了两种典型的操作任务：**推方块（Push）** 和 **抓取放置（Pick-and-Place）**。

### 核心算法组合
**DDPG + HER（Hindsight Experience Replay）+ 专家示教数据（Demonstration Data）+ 动作裁剪（Action Clip）**

### 依赖环境
| 依赖库 | 版本 | 用途 |
|--------|------|------|
| gym | 0.18.0 | 强化学习环境接口 |
| pybullet | 3.1.7 | 物理仿真引擎 |
| torch | 1.8.1 | 深度学习框架 |
| numpy | 1.19.2 | 数值计算 |
| mpi4py | 3.0.3 | 并行计算（已简化为单进程） |

---

## 二、观测空间（Observation Space）

### 2.1 观测空间结构

环境遵循 Gym Goal-Conditioned Environment 的标准格式，返回字典类型观测：

```python
{
    'observation': np.ndarray,       # 完整观测向量（扁平化）
    'achieved_goal': np.ndarray,     # 当前已达成的目标（物体当前位置）
    'desired_goal': np.ndarray       # 期望达成的目标（目标位置）
}
```

### 2.2 完整观测向量组成（30维）

| 分量 | 维度 | 说明 |
|------|------|------|
| end_pos | 3 | 末端执行器位置 (x, y, z) |
| gripperOrn | 3 | 夹持器姿态（欧拉角 roll, pitch, yaw） |
| gripper_linear_Velocity | 3 | 夹持器线速度 (vx, vy, vz) |
| gripper_angular_Velocity | 3 | 夹持器角速度 (wx, wy, wz) |
| blockPos | 3 | 物体位置 (x, y, z) |
| blockOrn | 3 | 物体姿态（欧拉角） |
| relative_pos | 3 | 物体相对于夹持器的位置 |
| block_linear_velocity | 3 | 物体线速度 |
| block_angular_velocity | 3 | 物体角速度 |

**总观测维度：30维**

### 2.3 目标空间

- **achieved_goal**: 物体当前位置（3维），当 `has_object=True` 时为方块位置
- **desired_goal**: 目标位置（3维），随机采样生成

### 2.4 观测预处理流程

```
原始观测 → clip(±200) → 标准化(减去均值/除以标准差) → clip(±5) → 网络输入
```

标准化器（Normalizer）在线更新统计量（均值和标准差），使用运行时的经验数据逐步调整。

---

## 三、动作空间（Action Space）

### 3.1 动作维度

**4维连续动作空间**：`[-0.5, 0.5]^4`

| 维度 | 含义 |
|------|------|
| action[0] | 末端执行器 X 轴相对位移 |
| action[1] | 末端执行器 Y 轴相对位移 |
| action[2] | 末端执行器 Z 轴相对位移 |
| action[3] | 夹爪开合控制（pick任务中有效，push任务中固定为0） |

### 3.2 动作执行流程

1. 动作输入 → 裁剪到 `[-0.5, 0.5]`
2. 基于当前末端位置计算绝对目标位置（带边界限制 x∈[-1,1], y∈[-1,1], z∈[0,1]）
3. 逆运动学（IK）求解关节角度
4. PyBullet 关节位置控制执行
5. 每个动作持续 `n_substeps=20` 个仿真步

### 3.3 探索策略

- **高斯噪声**：`noise_eps=0.01 * action_max * N(0,1)`
- **随机动作**：以 `random_eps=0.3` 的概率选择完全随机动作
- **训练后期裁剪**：epoch >= 100 时，动作裁剪到 `[-0.15, 0.15]` 以精细探索

---

## 四、奖励函数（Reward Function）

### 4.1 稀疏奖励设计

```python
def compute_reward(achieved_goal, desired_goal):
    distance = ||achieved_goal - desired_goal||_2
    if reward_type == 'sparse':
        return -(distance > distance_threshold).astype(np.float32)
    else:
        return -distance
```

- **距离阈值**：`distance_threshold = 0.05`（5厘米）
- **成功奖励**：当物体与目标距离 < 0.05m 时，奖励为 0（负成本最小化）
- **失败惩罚**：当距离 >= 0.05m 时，奖励为 -1

### 4.2 奖励特点

| 特性 | 说明 |
|------|------|
| 稀疏性 | 仅在目标达成时给予信号，中间过程无奖励引导 |
| 稀疏奖励挑战 | 智能体难以通过随机探索发现成功轨迹 |
| 解决方案 | HER + 专家示教数据缓解稀疏奖励问题 |

---

## 五、强化学习算法（DDPG）

### 5.1 算法架构

DDPG（Deep Deterministic Policy Gradient）是一种**基于演员-评论家（Actor-Critic）的离线强化学习算法**，适用于连续动作空间。

### 5.2 网络结构

#### Actor 网络（策略网络）
```
输入: [obs(30), goal(3)] → 33维
↓
Linear(33 → 256) → ReLU
↓
Linear(256 → 256) → ReLU
↓
Linear(256 → 256) → ReLU
↓
Linear(256 → 4) → Tanh × action_max
输出: 4维连续动作
```

#### Critic 网络（价值网络）
```
输入: [obs(30), goal(3), action(4)] → 37维
↓
Linear(37 → 256) → ReLU
↓
Linear(256 → 256) → ReLU
↓
Linear(256 → 256) → ReLU
↓
Linear(256 → 1)
输出: Q值（标量）
```

### 5.3 训练超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| lr_actor | 0.001 | Actor 学习率 |
| lr_critic | 0.001 | Critic 学习率 |
| gamma | 0.98 | 折扣因子 |
| polyak | 0.95 | 软更新系数 |
| batch_size | 256 | 训练批次大小 |
| buffer_size | 500,000 | 回放缓冲区大小 |
| n_epochs | 200 | 训练轮数 |
| n_cycles | 50 | 每轮采样周期数 |
| n_batches | 40 | 每周期网络更新次数 |

### 5.4 损失函数

```
Critic Loss: MSE(target_Q, real_Q)
Actor Loss: -mean(Q(s, π(s))) + action_l2 * mean(π(s)²)
```

### 5.5 目标网络更新

使用 Polyak 平均（软更新）：
```
θ_target ← (1 - α) * θ_target + α * θ_online
其中 α = 1 - polyak = 0.05
```

---

## 六、HER（Hindsight Experience Replay）

### 6.1 核心思想

HER 通过**目标重放（Goal Re-relabeling）** 解决稀疏奖励问题。即使智能体未能达成原定目标，它实际达到的状态也可以作为新的"目标"来生成有价值的训练样本。

### 6.2 实现机制

```python
# HER 重采样策略
future_p = 1 - (1 / (1 + replay_k))  # replay_k=4 时，future_p = 0.8

# 80% 的概率将目标替换为该 episode 中未来的实际达成目标
her_indexes = np.where(np.random.uniform(size=batch_size) < future_p)
future_t = t_samples + 1 + random_offset
transitions['g'][her_indexes] = episode_batch['ag'][episode_idxs[her_indexes], future_t]
```

### 6.3 HER 工作流程

1. 从回放缓冲区采样 `batch_size=256` 个转换
2. 以 80% 概率将目标重新标记为同一 episode 中未来某时刻的 achieved_goal
3. 使用重标记后的目标重新计算奖励
4. 将原始样本和 HER 样本混合用于训练

### 6.4 为什么 HER 有效

- 将"失败"的经验转化为"成功"的经验
- 显著增加有效训练样本的比例
- 使智能体学会"如何达到某个目标"而非"如何达到特定目标"

---

## 七、模仿学习（专家示教数据）

### 7.1 数据采集方法

专家数据通过**编程式轨迹（Programmed Trajectory）** 生成，而非人类遥操作：

```python
# Push 任务示教策略（分阶段启发式规则）
step 1-10:   固定动作 [0, -0.1, 0.1, 0]（接近物体）
step 11-20:  移动到物体侧方（准备推）
step 21-40:  向目标方向推动物体
step 41-60:  返回初始区域
step 61-80:  再次调整位置
step 81+:    最终推动到目标
```

### 7.2 数据格式

存储为 `.npz` 压缩格式：
```python
{
    'obs': 观测序列 [episode, timestep+1, obs_dim],
    'acs': 动作序列 [episode, timestep, action_dim],
    'ag':  达成的目标序列 [episode, timestep+1, goal_dim],
    'g':   期望目标序列 [episode, timestep, goal_dim],
    'info': 信息字典
}
```

### 7.3 数据注入

- 训练开始前，将 1000 条专家轨迹注入回放缓冲区
- 专家数据与在线采集数据混合存储
- HER 重采样机制同样适用于专家数据

### 7.4 模仿学习的作用

| 作用 | 说明 |
|------|------|
| 引导探索 | 为智能体提供成功的行为模式参考 |
| 加速收敛 | 减少冷启动阶段的盲目探索 |
| 数据增强 | 配合 HER 生成更多样化的训练样本 |

---

## 八、仿真训练（PyBullet）

### 8.1 仿真环境架构

```
bmirobotGymEnv (Gym Env 接口)
    ↓
bmirobotv0 (机械臂基类，封装 PyBullet 交互)
    ↓
PyBullet 物理引擎
    ↓
URDF 模型（机械臂 + 物体 + 场景）
```

### 8.2 仿真参数

| 参数 | 值 | 说明 |
|------|-----|------|
| timeStep | 1/240 ≈ 0.00417s | 仿真时间步长 |
| n_substeps | 20 | 每个 RL step 执行的仿真步数 |
| max_timesteps | 100 | 每个 episode 最大步数 |
| solverIterations | 150 | 约束求解器最大迭代次数 |
| gravity | (0, 0, -10) | 重力加速度 |

### 8.3 机械臂建模

- **模型来源**：自定义 URDF 描述文件
- **关节数**：24 个关节（7 个臂关节 + 夹爪关节）
- **控制方式**：逆运动学（IK）→ 关节位置控制
- **末端执行器**：Robotics Hand（带夹爪）
- **IK 求解器**：PyBullet 内置 IK，支持零空间关节限制

### 8.4 两种任务环境

#### Push 任务
- 目标：用末端将方块推到指定位置
- 动作：3D 位移 + 固定夹爪（不开合）
- 物体：可推动的方块

#### Pick-and-Place 任务
- 目标：抓取方块并放置到指定位置
- 动作：3D 位移 + 夹爪开合
- 自动抓取：当末端与方块距离足够近时自动闭合夹爪

### 8.5 重置随机化

每次 reset 时随机采样：
- 方块初始位置：x ∈ [0.15, 0.35], y ∈ [0.20, 0.50], z = 0.2
- 目标位置：随机分布（确保与方块距离 >= 0.15m）
- 物体姿态：随机旋转角度

---

## 九、VLA（Vision-Language-Action）分析

### 9.1 当前状态

**本项目未实现 VLA 架构。** 当前系统是一个纯 proprioceptive（本体感知）的强化学习环境，不具备以下 VLA 核心组件：

| VLA 组件 | 本项目状态 |
|----------|-----------|
| 视觉输入（像素级观测） | ❌ 无摄像头/图像输入 |
| 语言指令理解 | ❌ 无自然语言接口 |
| 多模态融合 | ❌ 仅使用数值型本体感知 |
| 大语言模型集成 | ❌ 无 LLM 组件 |

### 9.2 未来扩展路径

若要在本项目基础上构建 VLA 系统，需要：

1. **视觉观测**：在 PyBullet 中添加摄像头传感器，提取 RGB-D 图像
2. **视觉编码器**：添加 CNN/ViT 骨干网络处理图像输入
3. **语言接口**：添加文本编码器（如 CLIP text encoder）处理任务指令
4. **多模态融合**：将视觉特征、语言特征和本体感知特征融合
5. **策略头**：将融合后的特征输入策略网络

---

## 十、世界模型（World Model）分析

### 10.1 当前状态

**本项目未显式实现世界模型。** 训练完全依赖 PyBullet 物理引擎作为"隐式世界模型"进行环境交互。

### 10.2 未来扩展路径

若要在本项目中引入世界模型，可考虑：

| 类型 | 实现方式 |
|------|----------|
| 基于模型 RL | 学习动力学模型 f(s', r \| s, a)，用于 rollout 和规划 |
| 隐式世界模型 | 使用 VAE/GAN 在潜空间学习环境动态 |
| 预测模型 | 训练 RNN/Transformer 预测下一帧观测 |
| Dreamer 架构 | 在潜空间中进行想象 rollout 和策略优化 |

---

## 十一、数据采集流程

### 11.1 专家数据采集

```
get_demo_data_push.py / get_demo_data_pick.py
    ↓
[编程式轨迹生成器]
    ↓
[PyBullet 仿真环境]
    ↓
[成功轨迹过滤：仅保存 is_success=1.0 的轨迹]
    ↓
[npz 格式存储]
```

### 11.2 在线数据采集

```
DDPG Agent (探索策略)
    ↓
[Actor 网络 + 高斯噪声 + ε-随机动作]
    ↓
[PyBullet 仿真环境交互]
    ↓
[Episode 级数据存储到 Replay Buffer]
    ↓
[HER 重采样 + 专家数据混合]
```

---

## 十二、训练流程

### 12.1 完整训练流水线

```
┌─────────────────────────────────────────────────────────────┐
│                      train.py (入口)                         │
├─────────────────────────────────────────────────────────────┤
│  1. 环境初始化 (bmenv_push / bmenv_pick)                     │
│  2. 随机种子设置                                             │
│  3. 环境参数提取 (obs_dim, goal_dim, action_dim)              │
│  4. 创建 DDPG Agent                                         │
│     ├── Actor/Critic 网络                                   │
│     ├── 目标网络（复制初始权重）                              │
│     ├── 优化器 (Adam)                                       │
│     ├── Replay Buffer + HER Sampler                         │
│     ├── Normalizer (obs, goal)                              │
│     └── 专家数据注入 (可选)                                  │
│  5. 开始训练循环                                            │
├─────────────────────────────────────────────────────────────┤
│                     ddpg_agent.learn()                       │
├─────────────────────────────────────────────────────────────┤
│  for epoch in range(200):                                   │
│      for cycle in range(50):                                │
│          for rollout in range(2):                            │
│              ├── env.reset()                                │
│              ├── for t in range(100):                       │
│              │    ├── actor 前向推理 + 探索噪声              │
│              │    ├── env.step(action)                      │
│              │    └── 记录 (obs, ag, g, action)             │
│              └── buffer.store_episode()                     │
│          ├── normalizer.update()                            │
│          ├── for batch in range(40):                        │
│          │    ├── buffer.sample(256) + HER relabeling       │
│          │    ├── 标准化观测和目标                           │
│          │    ├── Critic 更新 (MSE loss)                    │
│          │    └── Actor 更新 (-Q + L2 reg)                  │
│          └── 软更新目标网络                                 │
│      └── eval: 25 次测试 rollout，计算成功率                 │
│      └── 保存模型 (每 epoch)                                │
└─────────────────────────────────────────────────────────────┘
```

### 12.2 关键训练策略

| 策略 | 实现 | 目的 |
|------|------|------|
| HER Future Sampling | 80% 概率重标记目标 | 缓解稀疏奖励 |
| 专家数据预填充 | 1000 条轨迹注入 buffer | 引导初始探索 |
| 动作裁剪 | epoch>=100 时 clip 到 ±0.15 | 精细探索 |
| Q-value 裁剪 | clip 到 [-clip_return, 0] | 训练稳定性 |
| 观测标准化 | 在线更新的 running mean/std | 数值稳定性 |

---

## 十三、部署/推理流程

### 13.1 模型加载

```python
# demo_push.py
o_mean, o_std, g_mean, g_std, model = torch.load(model_path)
actor_network = actor(env_params)
actor_network.load_state_dict(model)
actor_network.eval()
```

### 13.2 推理流程

```
加载模型 → 初始化环境 → 重置环境
    ↓
for t in range(max_steps):
    ├── obs, g = env.get_observation()
    ├── inputs = normalize(obs, g, mean, std)
    ├── action = actor(inputs)  # 无噪声的确定性策略
    ├── obs', reward, done, info = env.step(action)
    └── if success: break
    ↓
输出成功率统计
```

### 13.3 部署特点

- **确定性策略**：推理时无探索噪声
- **标准化一致性**：使用训练时保存的 mean/std
- **实时推理**：单进程顺序执行，适合离线评估

---

## 十四、项目文件结构总览

```
RL_arm_under_sparse_reward/
├── train.py                          # 训练入口
├── demo_push.py                      # 推理/演示入口
├── ddpg_agent.py                     # DDPG 智能体核心
├── models.py                         # Actor/Critic 网络定义
├── her.py                            # HER 重采样器
├── replay_buffer.py                  # 经验回放缓冲区
├── normalizer.py                     # 观测/目标标准化器
├── utils.py                          # 工具函数（MPI 同步已简化）
├── arguments.py                      # 训练配置参数
├── bmirobot_1000_push_demo.npz       # Push 任务专家数据
├── bmirobot_1000_pick_demo.npz       # Pick 任务专家数据
├── get_demo_data_push.py             # Push 数据采集脚本
├── get_demo_data_pick.py             # Pick 数据采集脚本
├── bmirobot_env/                     # 仿真环境模块
│   ├── bmirobot.py                   # 机械臂基类
│   ├── bmirobot_env_push_F.py        # Push 任务 Gym 环境
│   ├── bmirobot_env_pickandplace_v2.py # Pick 任务 Gym 环境
│   ├── bmirobot_push_F.py            # Push 任务环境配置
│   ├── bmirobot_pickandplace_v2.py   # Pick 任务环境配置
│   └── bmirobot_inverse_kinematics.py # 逆运动学求解
├── URDF_model/                       # URDF 机器人/物体模型
├── saved_models/                     # 训练模型保存目录
└── README.assets/                    # 文档资源
```

---

## 十五、技术栈总结

| 层级 | 技术 | 说明 |
|------|------|------|
| 仿真引擎 | PyBullet 3.1.7 | 物理仿真、IK 求解、碰撞检测 |
| RL 框架 | Gym 0.18.0 | 环境接口标准化 |
| 深度学习 | PyTorch 1.8.1 | 网络定义、自动微分、GPU 加速 |
| 算法 | DDPG | 确定性策略梯度 |
| 经验回放 | HER | 目标重放缓解稀疏奖励 |
| 模仿学习 | 专家示教 | 编程式轨迹引导探索 |
| 数据处理 | NumPy | 数值计算、数据存储 |
| 机器人建模 | URDF | 机械臂和物体描述 |

---

## 十六、局限性与改进方向

### 16.1 当前局限

1. **无视觉输入**：仅使用本体感知，缺乏像素级观测
2. **无语言理解**：任务目标硬编码，不支持自然语言指令
3. **无显式世界模型**：完全依赖仿真器，不支持模型基规划
4. **单环境训练**：未实现多任务/泛化训练
5. **仿真到现实差距**：仅在仿真中验证，无 Sim2Real 桥接

### 16.2 改进方向

1. 添加摄像头观测和视觉编码器
2. 集成语言指令接口（VLA 方向）
3. 引入世界模型进行想象 rollout
4. 实现课程学习（Curriculum Learning）
5. 添加 Sim2Real 转移策略（域随机化等）
