```markdown
# 项目交接文档：siMLPe 复现（CMU + 3DPW）

## 一、项目背景与目标

- 论文：**Back to MLP: A Simple Baseline for Human Motion Prediction (WACV 2023)**
- 代码仓库：siMLPe（MLP-based 人体运动预测）
- 目标：在 **CMU** 和 **3DPW** 数据集上训练并评估，复现论文结果。
- 老师额外要求：
  - CMU 使用 **25 个关节**（原始代码是 18 个）
  - 3DPW 使用 **23 个关节**（原始代码是 18 个）
  - 训练集与测试集需按论文标准划分（CMU 已手动划分出 CMU_test）

## 二、目录结构（关键部分）

```
D:\siMLPe\                          # 项目根目录（原名 pose_predictionv2，已改名）
├── data/
│   ├── amass/
│   │   ├── CMU/                    # 训练集（约82个受试者文件夹）
│   │   ├── CMU_test/               # 测试集（约21个受试者文件夹）
│   │   └── ...                     # 其他 AMASS 子集（暂不用）
│   ├── 3dpw/
│   │   └── sequenceFiles/
│   │       ├── train/
│   │       ├── test/
│   │       └── validation/
│   ├── amass_train.txt             # 内容：CMU
│   └── amass_test.txt              # 内容：CMU_test
├── body_models/
│   └── smpl_skeleton.npz           # 骨骼文件，必须存在
├── exps/
│   ├── baseline_amass/             # CMU 训练/评估脚本
│   │   ├── config.py
│   │   ├── model.py
│   │   ├── mlp.py
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── test_3dpw.py
│   │   └── run.sh
│   └── baseline_pw3d/              # 3DPW 训练/评估脚本（需完善）
│       ├── config.py
│       ├── model.py
│       ├── mlp.py
│       ├── train.py
│       ├── test.py
│       └── run.sh
├── lib/
│   └── datasets/
│       ├── amass.py                # CMU 训练集加载（已改25关节）
│       ├── amass_eval.py           # CMU 测试集加载（已改25关节）
│       ├── pw3d.py                 # 3DPW 训练集加载（待完善）
│       └── pw3d_eval.py            # 3DPW 评估加载（已改23关节）
└── utils/
    ├── logger.py
    ├── misc.py
    ├── pyt_utils.py
    └── ...
```

## 三、环境配置

- Conda 环境名：`simple_env`
- Python 版本：3.10
- 已安装依赖：
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
  pip install numpy easydict einops scipy six tqdm tensorboard matplotlib
  ```
- GPU：NVIDIA RTX 5060 Laptop (8GB VRAM)，CUDA 13.2，驱动 595.71

## 四、已完成的修改

### 1. 关节数修改（按老师要求）
- `lib/datasets/amass.py` 和 `amass_eval.py`：
  - 关节索引从 `[:, 4:22]`（18个）改为 `[:, 4:29]`（25个）
  - 输出维度变为 75（25×3）
- `lib/datasets/pw3d_eval.py`：
  - 保留 23 个关节，输出维度 69（23×3）
- `exps/baseline_amass/config.py`：
  - `C.motion.dim = 75`（CMU）
  - `C.batch_size = 64`（考虑8GB显存）
  - `C.num_workers = 0`（暂时，因为多进程报错）
- `exps/baseline_pw3d/config.py`：
  - `C.motion.dim = 69`（3DPW）
  - `C.batch_size = 32` 或更小
  - `C.num_workers = 0`

### 2. 路径修改
- 项目文件夹已从 `pose_predictionv2` 重命名为 `siMLPe`，以匹配 `config.py` 中 `C.repo_name = 'siMLPe'` 的自动路径查找逻辑。

### 3. 训练脚本修改
- `exps/baseline_amass/train.py`：
  - 导入了正确的 `AMASSDataset`
  - 注释掉了 `link_file(...)` 这一行，因为 Windows 没有 `ln` 命令
- `exps/baseline_pw3d/train.py`：
  - 需要确认导入的是 `PW3DDataset`（来自 `lib/datasets/pw3d.py`）
  - 同样注释 `link_file`

## 五、当前进度与遇到的问题

### CMU 训练
- 已经能够加载数据（进度条 100%），但终端一直不打印日志，疑似“卡住”。
- 任务管理器显示 GPU 利用率 43%，显存占用 1.8GB，说明**训练其实在跑**，只是 `print_every=100` 导致日志输出太慢。
- 尝试把 `print_every` 改成 1，但还没来得及测试。
- **多进程问题**：当 `num_workers=8` 时，Windows 上会报 `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase.`
  - 解决方法：将 `train.py` 中从 `model = Model(config)` 到 `writer.close()` 的所有代码包进 `if __name__ == '__main__':`，并整体缩进一级。
  - 这样之后，把 `config.py` 的 `C.num_workers` 改回 8，可以加速数据加载。

### 3DPW 训练
- `baseline_pw3d` 目录已复制，但 `train.py` 和 `test.py` 还未完全改好，需要：
  - `config.py`：`dim = 69`，`batch_size = 32`
  - `train.py`：导入 `PW3DDataset`，使用 `pw3d_target_length`
  - `test.py`：使用 `PW3DEval`，维度改为 23
  - `lib/datasets/pw3d.py`：需要确认已存在且输出 23 个关节（69维）

## 六、下一步任务（请 Cursor 协助完成）

1. **修复 CMU 训练的多进程报错**：
   - 将 `exps/baseline_amass/train.py` 的代码包进 `if __name__ == '__main__':` 并缩进。
   - 修改 `config.py`：`C.num_workers = 8`，`C.print_every = 1`（先这样便于观察）。
   - 运行 `python train.py`，确认训练正常输出日志，并每隔 5000 步保存模型到 `log/snapshot/`。

2. **跑通 CMU 训练**，完成 115000 次迭代（或至少到保存一个可用模型）。
   - 注意：8GB 显存，batch_size=64 可能偏大，若报 OOM 就降到 32。

3. **CMU 评估**：
   ```bash
   python test.py --model-pth log/snapshot/model-iter-115000.pth
   ```
   检查输出 8 个时间点（80ms~1000ms）的 MPJPE 误差。

4. **完善并跑通 3DPW 训练与评估**：
   - 修复 `baseline_pw3d` 下的所有文件（参考上面第四、五节的修改点）。
   - 确保 `lib/datasets/pw3d.py` 输出 23 个关节（69维）。
   - 训练 3DPW 模型，并用自己的测试集评估。
   - 注意：3DPW 原始有 26 个关节，需去掉 3 个冗余关节，保留 23 个。

5. **整理最终结果**：
   - CMU 和 3DPW 分别给出 8 个时间点的 MPJPE 表格。
   - 与论文原结果对比，分析差距原因（轻量化模型、单一数据集训练等）。

## 七、注意事项（避免踩坑）

- **Windows 路径**：统一使用反斜杠 `\`，但在 Python 字符串里用 `/` 或 `os.path.join`。
- **显存**：8GB 很紧张，任何 batch_size 超过 64 都可能 OOM。
- **多进程**：Windows 必须使用 `if __name__ == '__main__':`，否则 DataLoader 多进程会崩。
- **`link_file`**：Windows 不支持 `ln` 命令，必须注释掉。
- **数据划分**：确保 `data/amass/CMU` 是训练集，`data/amass/CMU_test` 是测试集，且 `data/amass_train.txt` 和 `amass_test.txt` 内容正确。
- **不要随意改超参数**：先跑通，再调优。
- **备份**：在改代码前，先复制一份 `train.py` 和 `config.py` 作为备份。

## 八、给 Cursor 的特别说明

请基于以上信息，协助我：
1. 自动修改 `train.py` 的 `if __name__ == '__main__':` 结构。
2. 检查 `baseline_pw3d` 下所有文件是否已按 23 关节修改完毕，若有遗漏请指出并给出修改代码。
3. 跑通 CMU 训练与评估，并整理结果。
4. 跑通 3DPW 训练与评估，并整理结果。

每次修改代码前，请先读取对应文件的当前内容，确认后再改。遇到报错，先分析原因，再给解决方案。谢谢！
```
