r"""G1 23DoF 独立 Parkour 训练（远程 192.168.32.3）。

仓库：/home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
任务：G1_23DoF-Parkour / G1_23DoF-Parkour-Play。
资产：data/robots/unitree_g1_23dof/scene_g1_23dof.xml，浮动 pelvis、23 个动作、24 个刚体。
动作：data/motions/g1_23_amp，16 段 / 10865 帧，120 Hz，源四元数 wxyz。
加载时按真实 joint_names 重排并转换为 SDK 的 xyzw；6 关键体顺序为双脚、
双膝、双手腕，与 LC 一致；使用真实 Newton FK，不用旧机器人关键体或伪造缓存。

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
  rsl_rl/rsl_rl/models/encoder_model.py                   uint8 深度 CNN + 四专家 MoE
  rsl_rl/rsl_rl/algorithms/ppo_amp.py                     PPO + AMP 判别器
  rsl_rl/rsl_rl/extensions/symmetry.py                    镜像增强 / PPO 前向结果复用

parkour_g1 不继承、不导入 manager_based/parkour；删除该旧任务目录不影响 G1。
通用 AMP 环境/动作数据管理器、robolab.sensors、terrains、utils 仍为公共基础设施。
旧 parkour 目录没有被删除；若存在，仍由 robolab.tasks 的自动发现机制注册。
manager_based/__init__.py 不再强制导入旧 parkour。

LC 训练配置对齐（2026-12-23）：
  对齐参考仓库 parkour/g1_parkour_env_cfg.py 的 G1ParkourEnvCfg 基类及
  G1ParkourRunnerCfg；不引入 Backward、StairEntry、Width 等额外实验任务。
  任务 ID 和独立 parkour_g1 结构保持不变，RSL-RL 实现从本仓库 rsl_rl/ 加载，
  不再使用 robolab.learning；已删除没有其他调用者的旧 MoE 和 PPOAMP 实现。
  actor.obs_normalization=True，4 专家、[256,128,64]，CNN 参数与 LC 一致；
  AMP 判别器 [512,256]，启用 mixed precision 和 reuse_actor_mean 镜像前向复用。
  相机 xyzw=(0.004363309284746571,0.4067366430758002,0,0.9135367613482678)，
  安装位置 (0.049,0.01,0.438)，俯仰随机化 ±5°；仅发射裁剪后的 32×18 深度射线，
  保留原焦距和裁剪后的主点，8 帧深度历史的策略输入不变。
  采用 LC 足部 22×9×3 / 膝部 10×10×31 网格及对应足部扫描范围，
  姿态和角速度惩罚参考 torso_link；link mass 随机化只匹配左右肢体，
  移除 LC 没有的额外 foot_torsional_friction 事件；Newton nconmax=256、njmax=2048。
  本地 g1_23_amp 目录保留：实际核对 16 个文件均为 120 Hz、23 关节、wxyz；
  loader 按双脚、双膝、双手腕顺序重算示范 FK，不把归档误当 xyzw 或仅改目录名。
  新实验目录 logs/rsl_rl/g1_parkour_amp，save_interval=2000。
  旧自定义 actor 的 gate/normalizer、AMP 判别器结构与新配置不兼容，
  应从头训练或加载匹配 LC 结构的完整检查点，不能直接续训旧 model_*.pt；
  不使用 strict=False 掩盖缺失参数。配置对齐不等于重新得到相同权重或相同步态。

  已验证（roblab 环境、物理 GPU1，没有停止其他训练）：
    原 train.py 入口，16 环境、1 次更新、384 步；烟测仅通过 CLI 将地形缩至 1×1。
    value loss=0.0492，symmetry loss=0.0030，AMP discriminator loss=0.6729，
    四专家门控占比分别约为 0.225、0.295、0.270、0.210，actor normalizer 的 count=384。
    检查点：logs/rsl_rl/g1_parkour_amp/2026-12-23_21-50-39_lc_alignment_smoke/model_0.pt。
    通过 play.py 使用的创建/加载/导出链路，加载该检查点后执行 20 步 Newton 仿真；
    观测 [1,624]、uint8 深度 [1,8,18,32]、动作 [1,23]，动作和关节位置均有限。
    JIT、完整 ONNX、深度编码器和 latent actor ONNX 均导出成功，
    三个 ONNX 通过 checker，并用 onnx.reference 实际推理；
    完整/拆分 ONNX 与 PyTorch 动作最大绝对误差 1.54e-8，JIT 误差 1.49e-8。
    完整策略 ONNX 为 57 节点，obs[1,624]+depth[1,8,18,32] -> actions[1,23]。
    unittest discover 的全部 3 个 G1 测试通过，涵盖运动学镜像、
    镜像前向复用的损失/梯度等价及所有机器人视觉网格的单次自遮挡绑定。
    临时导出目录已自动清理；没有验证图形窗口、长期训练或已收敛跑酷表现。
    上述 model_0.pt 仅为链路烟测权重，不应作为已训练好的部署策略。

当前默认训练环境（2026-12-18 重建）：
  conda activate roblab
  路径：/home/haitao/anaconda3/envs/roblab。
  旧 Python 3.11 环境已备份为 roblab_orig，可单独激活，不作为当前 G1 的训练环境。
  Python 3.12.13；IsaacLab 3.0.0；Newton 1.6.1；RSL-RL 5.5.1；
  Torch 2.11.0+cu130 / CUDA 13.0；TensorBoard 2.22.0。
  本仓库已 editable 安装。G1 的 actor 和 PPO/AMP 均使用本仓库 rsl_rl/，
  RSL-RL 5.5.1 的 editable 安装已实际解析到该目录，未修改训练环境的包安装。
  不导入另一个 RoboLab 工作区；环境重建的历史上游安装记录见后文。
  新 SDK 的无界面参数为 --viz none，不是 --headless。
  历史独立环境 /home/haitao/ISAAC/env_robolab_g1_23 仍保留，未修改。

播放最新已保存策略（在远程机器的图形桌面终端执行）：

  source /home/haitao/anaconda3/etc/profile.d/conda.sh
  conda activate roblab
  cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
  CUDA_VISIBLE_DEVICES=0 python -u scripts/rsl_rl/play.py \
    --task G1_23DoF-Parkour-Play --num_envs 1 \
    --device cuda:0 --viz newton --real-time

  不传 --checkpoint，按 load_run/load_checkpoint 自动选择最新训练目录和权重。
  固定某个权重时，额外传 --checkpoint /absolute/path/model_N.pt。
  播放初始化和策略加载、导出完成后，终端保留
  [INFO] Loaded policy checkpoint: /absolute/path/model_N.pt
  该信息在启动进度界面关闭后打印，不再被启动日志捕获并丢弃。
  自动选择只在启动时执行，不会随训练产生新 checkpoint 自动切换权重。
  G1_23DoF-Parkour-Play 对齐 LC：1×1 地形、初始等级 0、无随机边界隔墙，
  默认 10 环境，可用 --num_envs 覆盖。G1_23DoF-Parkour 保留训练地形和隔墙概率。
  要按训练配置播放，使用 G1_23DoF-Parkour 并传 --train_env_cfg。
  播放前用 nvidia-smi 确认所选物理 GPU 的显存；请勿据此停止其他已有任务。
  纯 SSH 没有图形显示会话时不能弹出窗口；无窗口验证可改为 --viz none。
  播放只恢复 actor，并先在 CPU 反序列化，避免恢复训练用 AMP replay/优化器。
  当前 LC 对齐后的训练、检查点、仿真与导出验证见上方；旧检查点的历史验证见下方。

历史播放导出兼容性修复（2026-12-18，切换 LC 之前）：
  保留 from rsl_rl.models.encoder_model import EncoderModel 的真实运行时导入，
  不放入 TYPE_CHECKING，不通过假模块、异常捕获或改名绕过。
  原环境装的是不包含该模块的上游包；现安装本仓库内的 RSL-RL 5.5.1：
    python -m pip install --no-deps --no-build-isolation -e ./rsl_rl
  此命令在 roblab 环境、仓库根目录运行；按旧环境快照重建后也需执行。
  原包和 dist-info 已备份到：
    /home/haitao/dev_thsHumanoidRobot_ws/rsl_rl_import_repair_ubaatfwp/
  string_to_callable 的 module:attribute 格式本身正确，原 ValueError 包装的是
  导出模块内部的导入异常。仓库版 OnPolicyRunner.export_policy_to_onnx
  同样只接受 path、filename、verbose，调用时移除不支持的 external_data 参数。
  当时 G1 使用 robolab.learning.encoder_moe_model.EncoderMoEModel，
  当时未更换策略架构、权重、奖励、执行器、PPO/AMP 参数或 Torch/IsaacLab/CUDA。
  在 roblab 中使用原 play.py 入口、G1_23DoF-Parkour、1 环境、GPU1、
  --viz none 和 2026-12-18_11-57-15/model_1100.pt 完成验证：
  JIT 可加载，完整策略、深度编码器、latent actor 的 ONNX 均通过 checker；
  随后运行 10 步真实策略推理和 Newton 仿真，观测及 23 维关节位置均有限。
  导出写入临时目录后清理，未覆盖原导出产物；深度编码器现有 4 项测试通过。
  此次未验证图形窗口，也不代表已收敛或长期播放稳定性。
  当前 pip check 另报告 isaacsim-asset-isolated/isaacsim-robot-schema 6.2.0.0
  与 newton-usd-schemas 0.9.0、usd-exchange 3.0.1、usd-optimize 1.3.1
  的版本约束冲突；本次未安装、卸载或修改这些包，不宣称环境依赖检查通过。

训练指令（手动启动；先确认没有重复训练和显存冲突）：

  source /home/haitao/anaconda3/etc/profile.d/conda.sh
  conda activate roblab
  cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
  CUDA_VISIBLE_DEVICES=1 python -u scripts/rsl_rl/train.py \
    --task G1_23DoF-Parkour \
    --num_envs 2048 --max_iterations 30000 \
    --device cuda:0 --logger tensorboard --viz none \
    --run_name g1_23_roblab

CUDA_VISIBLE_DEVICES=1 选择物理 GPU1；程序内 cuda:0 为该卡的逻辑编号。
本次重建在物理 GPU1 完成短训练后正常退出；未停止或重启其他训练进程。

历史持久会话（仅在 tmux ls 仍列出该会话时使用）：
  tmux attach-session -t g1_23_30000
  按 Ctrl-b，再按 d：退出查看，不停止训练。

历史正式日志和权重（不是本次环境重建的短训练）：
  logs/g1_23_30000_console_active.log
  logs/rsl_rl/g1_23_parkour/2026-12-10_20-19-56_g1_23_standalone_stable_pd/
  目录内 params/env.yaml、params/agent.yaml 保存本次完整配置；
  TensorBoard events 保存曲线；按 save_interval 保存 model_*.pt，本轮配置为 100。
  检查点包含 actor、critic、优化器、AMP 判别器/归一化、判别器优化器及 replay。
  上游迭代从 0 计数：30000 次更新对应迭代 0..29999。
该历史任务从头训练，不续用早期试跑权重；早期日志保留用于排查。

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

## roblab 环境报错原因与重建记录

### 原始错误

在原 roblab 中执行用户的 train.py 命令，首先报：

```text
ModuleNotFoundError: No module named 'pxr'
```

实际导入链进入了另一个项目
`/home/haitao/dev_thsHumanoidRobot_ws/RoboLab/robolab/robolab/tasks/__init__.py`，
随后进入旧 SDK
`/home/haitao/ISAAC/IsaacLab-main/source/isaaclab/` 下的 mesh.py，
由其中的 `from pxr import Usd, UsdGeom` 触发错误。

根因是整套环境和 editable 路径不匹配，而不只是缺少一个 Python 模块：

| 项目 | 原 roblab（现 roblab_orig） | 重建后的 roblab |
| --- | --- | --- |
| Python | 3.11.15 | 3.12.13，满足 setup.py 的 >=3.12,<3.13 |
| IsaacLab | 0.54.4，指向旧 IsaacLab-main | 3.0.0，位于新环境 site-packages |
| Torch | 2.7.0+cu128 | 2.11.0+cu130 |
| robolab 来源 | 另一个 RoboLab 工作区 | 当前 robolab_ws/robolab |
| RSL-RL 来源 | 当前仓库的旧 rsl_rl fork | 新环境中的上游 rsl-rl-lib 5.5.1 |
| 无界面参数 | 原命令传 --headless | 新入口使用 --viz none |

当前 train.py 调用 `isaaclab_rl.entrypoints.backends.train_rsl_rl.run`，
不能用给旧环境单独补装 pxr 的方式替代 SDK/Python/导入路径迁移。
未修改源代码中的训练入口、奖励、执行器、相机或 PPO/AMP 超参数来绕过错误。

### 备份与最终依赖

旧环境通过 conda rename 保留为：
`/home/haitao/anaconda3/envs/roblab_orig`。
已实际运行其 Python，确认仍为 Python 3.11.15，sys.prefix 指向 roblab_orig。
切回旧项目可使用 `conda activate roblab_orig`；这不表示旧环境能训练当前 G1。

重建首先参考已验证的独立环境依赖，然后清除了它携带的可选组件冲突：
`isaacsim-asset-isolated==6.2.0.0` 和 `isaacsim-robot-schema==6.2.0.0`
要求 `usd-exchange==2.3.0`，但 IsaacLab 3.0.0 要求 `3.0.1`；
资产组件 6.2.0.1 补丁版也无法消除这个互斥约束。
新环境不安装这两个可选组件，保留 SDK 要求的 usd-exchange 3.0.1、
newton-usd-schemas 0.9.0 和 usd-optimize 1.3.1。
当前任务使用 Newton 原生 MJCF，已在移除这两个组件后完成真实短训练。
不要直接执行 `pip install isaaclab[importers]` 把冲突重新装回；
本环境未承诺支持其他依赖这些可选组件的 Isaac Sim 导入工作流。

所有重建快照保存在：
`/home/haitao/dev_thsHumanoidRobot_ws/roblab_env_rebuild_RuZLUl/`。

- `roblab_orig-environment.yml`：旧环境重建前的 conda 导出。
- `roblab_orig-pip-freeze.txt`：旧环境重建前的 Python 包和 editable 路径。
- `g1-working-requirements.txt`：原独立环境参考快照，含上述可选组件冲突，
  不应当作为最终版本重新安装。
- `roblab-repaired-conda-explicit.txt`：新环境的 conda 精确包来源。
- `roblab-repaired-requirements.txt`：新环境最终 Python 包快照，包含当前仓库的 editable 安装。
- `roblab-repaired-environment.yml`：新环境完整 conda/pip 导出。
- `train-smoke.log`：本次真实训练控制台日志。

### 重建命令

下面提供按最终快照重新创建环境的命令；本次实际创建命令另列在代码块下方。
当前两个环境已存在，不要重复执行重命名或覆盖备份。
如果以后重新创建，请先保存当时的环境，并确认目标名称未被使用。

```bash
source /home/haitao/anaconda3/etc/profile.d/conda.sh
conda deactivate
SNAP=/home/haitao/dev_thsHumanoidRobot_ws/roblab_env_rebuild_RuZLUl

# 本次原环境已完成这一步，禁止对当前新环境重复执行。
CONDA_OFFLINE=true conda rename -n roblab roblab_orig -y

# 使用最终快照重建，不使用带可选组件冲突的参考快照。
conda create -n roblab --file "$SNAP/roblab-repaired-conda-explicit.txt" -y
uv pip install --python /home/haitao/anaconda3/envs/roblab/bin/python \
  --link-mode hardlink --no-deps --index-url https://pypi.org/simple \
  -r "$SNAP/roblab-repaired-requirements.txt"
uv pip check --python /home/haitao/anaconda3/envs/roblab/bin/python
```

完整 freeze 已固定依赖闭包，故按快照安装时使用 --no-deps，随后做一致性检查。
本次新 conda 环境实际用以下命令创建，再安装并清理参考依赖：
`conda create -n roblab python=3.12.13 pip --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main -y`。

本机访问 repo.anaconda.com 被拒绝，且旧 libnsl 缓存来源记录与环境记录不一致，
最初 conda rename 因此失败，原环境未被删除。下载清华镜像中同一版本的
libnsl 包并核对 MD5 相同后，重新登记本地来源，再完成离线重命名：

```bash
# libnsl-2.0.0-h5eee18b_0.conda 已保存在 SNAP 中；未改变 libnsl 版本。
conda install -n roblab --offline --force-reinstall --no-deps \
  "$SNAP/libnsl-2.0.0-h5eee18b_0.conda" -y
CONDA_OFFLINE=true conda rename -n roblab roblab_orig -y
```

这两条也是当时的操作记录，不要在当前已重建环境上执行。
另将原环境中无法读取的 Kit screenshots 目录由权限 000 调整为用户可读写访问，
以便完整备份。除此之外没有删除原环境依赖。
远程访问 files.pythonhosted.org 部分 wheel 下载超时；
NVIDIA 的 USD 包可通过 `--extra-index-url https://pypi.nvidia.com` 获取。
没有修改全局 conda/pip 源配置。

### 实际短训练及产物

```bash
source /home/haitao/anaconda3/etc/profile.d/conda.sh
conda activate roblab
cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
CUDA_VISIBLE_DEVICES=1 python3 -u scripts/rsl_rl/train.py \
  --task G1_23DoF-Parkour --num_envs=2048 \
  --device cuda:0 --logger tensorboard --viz none \
  --max_iterations 2 \
  --experiment_name g1_23_roblab_rebuild_smoke --run_name roblab_py312
```

实际使用 `/home/haitao/anaconda3/envs/roblab/bin/python3`，
在物理 GPU1 的 RTX 3090 上创建 2048 环境，完成迭代 0、1，共 98304 步，
正常退出。最终 uv pip check 检查 203 个包，报告 All installed packages are compatible。
第二轮 value loss = 45.8973159790，AMP discriminator loss = 0.1272886097。
只验证启动、真实仿真和 PPO/AMP 更新可用，不代表策略收敛或长期训练稳定性。
未启动 30000 轮任务，GPU1 在验证结束后释放。

独立实验目录：
`logs/rsl_rl/g1_23_roblab_rebuild_smoke/2026-12-18_11-31-35_roblab_py312/`。
已核对 model_0.pt（154850771 字节）、model_1.pt（240965139 字节）、
params/env.yaml、params/agent.yaml 和 TensorBoard events 文件实际存在。
使用 TensorBoard EventAccumulator 读取实际事件，61 个 scalar 标签全部为有限数，
Loss/value 与 Loss/amp/disc_loss 均包含两轮数据；未进行浏览器界面验证。

启动仍有上游非致命提示：opacity 取首值、颜色替换接口将弃用、
torch.meshgrid 将要求 indexing，以及碰撞接触缓冲区容量自动估算。
本次未隐藏这些提示，也未为消除提示修改物理参数。

### 需要撤销重建时

通常只需 `conda activate roblab_orig`，即可回到旧依赖。
只有确实要恢复旧命名时，先退出环境、停止使用这些环境的自己的进程，
确认 roblab_g1_fixed 不存在，再执行以下命令，保留新旧两套环境而不删除：

```bash
conda deactivate
CONDA_OFFLINE=true conda rename -n roblab roblab_g1_fixed -y
CONDA_OFFLINE=true conda rename -n roblab_orig roblab -y
```

此回滚未执行；当前仍是 roblab = 新训练环境、roblab_orig = 旧环境备份。
"""