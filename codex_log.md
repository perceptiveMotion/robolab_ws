已完成第一版 G1 + SSR 训练架构，所有代码均在 parkour_g1_ssr 目录下，保留你的 G1 23 自由度机器人和原有 16 段 AMP 参考运动数据。

### 已实现的论文模块

| SSR 论文方法 | 实现情况 |
|---|---|
| 单阶段视觉强化学习 | 已实现 |
| 等变 CNN + MLP + GRU | 已实现 |
| 地形重建、VAE、速度估计 | 已实现 |
| 五专家 MoE Actor | 已实现 |
| 三个独立 Critic | 已实现 |
| Imagined Foothold Guidance 落脚预测 | 已实现 |
| 潜变量镜像数据增强 | 已实现 |
| 五个地形专属 AMP 判别器 | 已实现 |
| 五类地形、20 级课程 | 已实现 |
| 四个独立 Adam 优化器 | 已实现 |

### 核心代码

- networks.py — 网络架构
- learner.py — SSR 训练算法
- ssr.py — 奖励、观测和控制命令
- README.md — 架构说明及后续调试事项

### 训练入口

python scripts/rsl_rl/train.py \
    --task G1_23DoF-Parkour-SSR \
    --num_envs 32 \
    --logger tensorboard \
    --viz none

### 当前进度

已通过 Python 语法检查和 CPU 模拟数据的一轮训练更新，等变镜像误差约为 2.98e-8。

尚未进行 Isaac Lab / Newton 实际仿真训练。 现有 AMP 数据缺少跨沟和平台专属动作，暂时复用前行示范。部分域随机化参数也有待进一步对齐。

按照你的补充要求，这轮先完成架构搭建，后续再逐模块测试、修复 Bug 和调整训练参数