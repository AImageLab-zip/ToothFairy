# nnU-Net v2 与 Weights & Biases (wandb) 集成指南

## 概述

nnU-Net v2 现在已经集成了 Weights & Biases (wandb) 支持，可以自动将训练过程中的所有指标、损失、学习率等数据同步到 wandb 平台，方便实时监控训练进度和结果分析。

## 安装要求

```bash
pip install wandb
```

## 使用方法

### 1. 登录 wandb

在开始训练之前，需要先登录到你的 wandb 账户：

```bash
wandb login
```

### 2. 设置环境变量（可选）

你可以设置以下环境变量来自定义 wandb 行为：

```bash
export WANDB_PROJECT="your_project_name"  # 设置项目名称
export WANDB_ENTITY="your_username"       # 设置用户名/团队名
export WANDB_MODE="online"                # 设置模式（online/offline）
```

### 3. 开始训练

正常使用 nnU-Net v2 的训练命令即可，系统会自动：

- 初始化 wandb 运行
- 记录训练配置参数
- 实时同步训练指标
- 记录网络架构信息
- 在训练结束时自动关闭

## 自动记录的指标

### 训练指标
- `train_losses`: 训练损失
- `val_losses`: 验证损失
- `mean_fg_dice`: 平均前景 Dice 分数
- `ema_fg_dice`: 指数移动平均 Dice 分数
- `dice_per_class_or_region`: 每个类别/区域的 Dice 分数
- `lrs`: 学习率
- `epoch_time_seconds`: 每轮训练时间

### 配置信息
- 数据集名称和配置
- 网络架构参数
- 训练超参数
- 设备信息
- 网络参数数量统计

### 验证指标
- 验证完成状态
- 平均验证 Dice 分数

## 自定义配置

如果你想自定义 wandb 项目名称或运行名称，可以修改 `nnUNetTrainer.py` 中的相关代码：

```python
# 在 __init__ 方法中修改
project_name = "your_custom_project_name"
run_name = f"your_custom_run_name_{self.plans_manager.dataset_name}"
```

## 注意事项

1. **DDP 训练**: 在分布式训练中，只有 rank 0 的进程会记录到 wandb
2. **错误处理**: 如果 wandb 记录失败，系统会打印警告但不会中断训练
3. **性能影响**: wandb 记录对训练性能影响很小，但建议在网络良好的环境下使用
4. **离线模式**: 如果网络不可用，可以设置 `WANDB_MODE=offline` 来离线记录

## 故障排除

### wandb 无法连接
- 检查网络连接
- 确认 `wandb login` 是否成功
- 检查防火墙设置

### 指标记录不完整
- 确认 wandb 版本是否最新
- 检查是否有权限问题
- 查看控制台警告信息

### 性能问题
- 考虑使用 `WANDB_MODE=offline` 离线记录
- 减少 `wandb.watch` 的 `log_freq` 参数

## 示例输出

在 wandb 界面中，你将看到类似这样的训练曲线：

- 训练损失 vs 验证损失
- Dice 分数变化趋势
- 学习率调度
- 每轮训练时间
- 网络参数分布

这些信息将帮助你更好地理解和优化训练过程。
