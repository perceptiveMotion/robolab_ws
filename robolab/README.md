r"""G1 23DoF 独立 Parkour 训练（远程 192.168.32.3）。

仓库：/home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
任务：G1_23DoF-Parkour / G1_23DoF-Parkour-Play。
资产：data/robots/unitree_g1_23dof/scene_g1_23dof.xml，浮动 pelvis、23 个动作、24 个刚体。
动作：data/motions/g1_23_amp，16 段 / 10865 帧，120 Hz，源四元数 wxyz。
加载时按真实 joint_names 重排并转换为 SDK 的 xyzw；6 关键体顺序为双脚、
双手腕、双膝，使用真实 Newton FK，不用旧机器人关键体或伪造缓存。

配置与扩展位置：
  robolab/assets/robots/unitree_g1.py                       机器人 / PD / 关节顺序
  robolab/tasks/manager_based/parkour_g1/parkour_env.py     独立环境实现
  robolab/tasks/manager_based/parkour_g1/parkour_env_cfg.py  独立观测 / 奖励 / 事件
  robolab/tasks/manager_based/parkour_g1/g1_parkour_env_cfg.py  G1 传感器 / 动作数据
  robolab/tasks/manager_based/parkour_g1/terrain_generator_cfg.py  地形
  robolab/tasks/manager_based/parkour_g1/managers/          多组奖励管理器
  robolab/tasks/manager_based/parkour_g1/mdp/               G1 本地 MDP
  robolab/tasks/manager_based/parkour_g1/mdp/symmetry/g1.py  按关节名称的 G1 镜像
  robolab/tasks/manager_based/parkour_g1/agents/g1_parkour_agent_cfg.py  PPO/AMP 参数
  robolab/tasks/manager_based/parkour_g1/agents/exporter.py 策略导出
  robolab/learning/encoder_moe_model.py                    uint8 深度 CNN + 四专家 MoE
  robolab/learning/ppo_amp.py                              上游 PPO + 真实 AMP 判别器

parkour_g1 不继承、不导入 manager_based/parkour；删除该旧任务目录不影响 G1。
通用 AMP 环境/动作数据管理器、robolab.sensors、terrains、utils 仍为公共基础设施。
旧 parkour 目录没有被删除；若存在，仍由 robolab.tasks 的自动发现机制注册。
manager_based/__init__.py 不再强制导入旧 parkour。

已准备的独立环境（不修改原 conda 环境）：
  /home/haitao/ISAAC/env_robolab_g1_23
  Python 3.12；IsaacLab 3.0.0；Newton 1.6.1；RSL-RL 5.5.1；Torch 2.11.0 / CUDA 13.0。
  本仓库已 editable 安装。PPO/AMP 扩展在本仓库，不覆盖旧 RSL-RL fork。
  新 SDK 的无界面参数为 --viz none，不是 --headless。

播放最新已保存策略（在远程机器的图形桌面终端执行）：

  source /home/haitao/ISAAC/env_robolab_g1_23/bin/activate
  cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
  CUDA_VISIBLE_DEVICES=0 python -u scripts/rsl_rl/play.py \
    --task G1_23DoF-Parkour-Play --num_envs 1 \
    --device cuda:0 --viz newton --real-time

  不传 --checkpoint，按 load_run/load_checkpoint 自动选择最新训练目录和权重。
  固定某个权重时，额外传 --checkpoint /absolute/path/model_N.pt。
  当前训练使用 GPU1 且显存紧张，播放选择空闲的物理 GPU0；请勿停止训练。
  纯 SSH 没有图形显示会话时不能弹出窗口；无窗口验证可改为 --viz none。
  播放只恢复 actor，并先在 CPU 反序列化，避免恢复训练用 AMP replay/优化器。
  已无窗口实测：自动加载最新目录的 model_100.pt，执行五步真实策略推理与
  Newton 仿真，23 维动作和关节状态均为有限数，策略导出成功。

训练指令（正式任务已在运行；不要重复启动同一训练）：

  source /home/haitao/ISAAC/env_robolab_g1_23/bin/activate
  cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
  CUDA_VISIBLE_DEVICES=1 python -u scripts/rsl_rl/train.py \
    --task G1_23DoF-Parkour \
    --num_envs 2048 --max_iterations 30000 \
    --device cuda:0 --logger tensorboard --viz none \
    --run_name g1_23_standalone_stable_pd

CUDA_VISIBLE_DEVICES=1 选择物理 GPU1；程序内 cuda:0 为该卡的逻辑编号。
启动修复验证使用空闲 GPU0；原有 GPU1 正式训练没有被停止或重启。

历史持久会话（仅在 tmux ls 仍列出该会话时使用）：
  tmux attach-session -t g1_23_30000
  按 Ctrl-b，再按 d：退出查看，不停止训练。

当前正式日志和权重：
  logs/g1_23_30000_console_active.log
  logs/rsl_rl/g1_23_parkour/2026-12-10_20-19-56_g1_23_standalone_stable_pd/
  目录内 params/env.yaml、params/agent.yaml 保存本次完整配置；
  TensorBoard events 保存曲线；按 save_interval 保存 model_*.pt，本轮配置为 100。
  检查点包含 actor、critic、优化器、AMP 判别器/归一化、判别器优化器及 replay。
  上游迭代从 0 计数：30000 次更新对应迭代 0..29999。
  本次从头训练，不续用早期试跑权重；早期日志保留用于排查。

math_utils 启动错误修复：
  parkour_g1/mdp/commands/pose_velocity_command.py 补充
  import isaaclab.utils.math as math_utils，修复速度箭头函数的缺失引用。
  根姿态通过 root_quat_w.torch 传入 quat_mul，适配 IsaacLab 3 的 ProxyArray。
  不通过关闭可视化或捕获异常绕过问题，不修改 PPO/AMP 参数。
  使用上述独立环境，在物理 GPU0 创建 2048 个真实 G1 环境，
  实际调用完整目标/当前速度箭头回调，四向箭头世界方向最大误差 6.49e-7 内。
  同一真实 train.py 入口随后完成两轮 PPO/AMP 更新（98304 步），正常退出；
  第二轮 value loss 0.5480、AMP discriminator loss 0.1224，均为有限数。
  验证日志单独存放于 logs/rsl_rl/g1_23_math_utils_smoke/
  2026-12-10_20-54-26_math_utils_startup_smoke/，不影响正式实验的最新权重选择。
  此验证只证明修复后的启动与更新可用，不代表已完成 30000 轮或策略已收敛。

物理配置修复：
  G1_23DOF_CFG.actuators["wrists"].armature 从 0.001 改为 0.01。
  原值在 0.005 s 显式 PD 下，即使目标固定，也会出现约 +/-50 rad/s、
  +/-25 Nm 的交替饱和振荡。只修改 armature 的同条件对照中，8 个腕关节
  稳态速度 RMS 降至约 0.00093--0.00266 rad/s，未修改奖励或终止条件。
  修正后正常随机化的 16 环境实际腕部 armature 范围为 0.00818--0.01199；
  已重新完成独立目录中的真实 PPO/AMP 更新及完整断点恢复。

已完成的实际验证：
  - 真实 MJCF 的动作镜像与全部刚体的反射位置/旋转一致，回归测试通过。
  - 将代码复制到不含 manager_based/parkour 的隔离目录，链接真实 data，
    创建并重置 16 个真实 Newton G1 环境，完成两轮 PPO 与 AMP 参数更新。
  - 动作 23 维；默认 pelvis 高度 0.793 m；SDK 四元数 xyzw。
  - policy [N,624]，depth uint8 [N,8,18,32]，critic [N,2496]，
    disc 与 disc_demo 均为 [N,3,73]；观测与训练参数有限数检查通过。
  - 实际保存并恢复完整 AMP 判别器、优化器和 replay；核对恢复后的张量。
  - 实测 pelvis 相对环境原点高度为 0.793 m，没有重复叠加导入偏移；
    强制真实落地触发自动重置后，pelvis/torso 接触力及历史清零。
  - 用真实 smoke 权重验证 JIT、完整 ONNX 及分离 encoder/actor 图；
    JIT 与原模型误差 0，ONNX 数值最大误差低于 6e-8。
    此项仅验证导出格式，不代表该两轮 smoke 权重可作为已收敛策略部署。
  - 正式 1024 环境 / 30000 次更新任务已保存 model_0.pt 并进入持续优化。

深度相机目标网格命名修复：
  启动时的 ValueError: Site 'ft_16' ... matched no builder bodies
  来自相机自遮挡目标：刚体名为 torso_link，实际视觉网格名为
  torso_link_23dof_rev_1_0，不能假设二者相同。
  get_link_prim_targets 新增 mesh_names 映射；G1 配置显式指定躯干网格名。
  保留相机、动态网格跟踪和其他调用者原有的默认命名规则，
  不修改执行器 Kp/Kd、奖励或 PPO/AMP 超参数。
  tests/test_g1_23_raycast_targets.py 按真实 MJCF 的主视觉网格名，
  检查每个刚体的主视觉网格均恰好匹配一个相机目标。
  在独立环境中运行 unittest discover，新增测试与原有关节镜像测试均通过。
  物理 GPU1、2048 环境、原 train.py 入口完成两轮 PPO/AMP 更新，
  共 98304 步；第二轮 value loss 56.5374，AMP discriminator loss 0.1271。
  验证正常退出，保存 model_0.pt 和 model_1.pt；未启动 30000 轮长任务。
  独立验证目录：
  logs/rsl_rl/g1_23_mesh_target_smoke/2026-12-16_22-06-04_mesh_target_fix_smoke/
  原训练命令继续使用，不需要禁用相机或修改 CUDA 设备编号。

以上证明启动、仿真、优化及断点恢复可用，不代表已完成 30000 轮或步态已收敛。
"""