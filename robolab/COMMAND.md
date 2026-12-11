""" bash
已准备的独立环境（不修改原 conda 环境）：
  /home/haitao/ISAAC/env_robolab_g1_23
  Python 3.12；IsaacLab 3.0.0；Newton 1.6.1；RSL-RL 5.5.1；Torch 2.11.0 / CUDA 13.0。
  本仓库已 editable 安装。PPO/AMP 扩展在本仓库，不覆盖旧 RSL-RL fork。
  新 SDK 的无界面参数为 --viz none，不是 --headless。

  cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws
  
  source /home/haitao/ISAAC/env_robolab_g1_23/bin/activate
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



  cd /home/haitao/dev_thsHumanoidRobot_ws/robolab_ws

  source /home/haitao/ISAAC/env_robolab_g1_23/bin/activate
  CUDA_VISIBLE_DEVICES=1 python -u scripts/rsl_rl/train.py \
    --task G1_23DoF-Parkour \
    --num_envs 2048 --max_iterations 30000 \
    --device cuda:0 --logger tensorboard --viz none \
    --run_name g1_23_standalone_stable_pd

CUDA_VISIBLE_DEVICES=1 选择物理 GPU1；程序内 cuda:0 为该卡的逻辑编号。
启动修复验证使用空闲 GPU0；原有 GPU1 正式训练没有被停止或重启。

"""