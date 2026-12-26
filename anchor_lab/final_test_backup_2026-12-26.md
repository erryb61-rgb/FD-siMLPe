# FD-siMLPe 最终测试保底版（backup）｜2026-12-26

六组训练继续运行，训练完成后再更新最终版。未改配置、进程或 35,000 步训练计划。

## 17:13 复查 · R2_2026 第 15,000 步

**本次 S5 前四时点平均为 35.504506 mm，比上一版 C2 增加 0.486574 mm。** [R2 原始 JSON](final_test_backup_2026-12-26_R2_2026_step15000.json)

截至本轮，六组都已保存第 15,000 步权重。R1、R2、R3 的 S11 八时点平均分别为 55.657300、55.294623、56.020190 mm。R2_2026 第 15,000 步 S11 为 55.294623236787935 mm，优于上一版 C2 的 55.49056548230292 mm，降低 0.195942 mm，故触发补测。S11 与 S5 短时指标变化方向相反，仍按 S11 选模，未依据 S5 调参或回选。

| S5 MPJPE（mm） | 80 ms | 160 ms | 320 ms | 400 ms | 四时点平均 |
|---|---:|---:|---:|---:|---:|
| C2_2026 · 15000 | 9.811792 | 22.348054 | 48.120941 | 59.790943 | 35.017932 |
| R2_2026 · 15000 | 10.035713 | 22.703790 | 48.783129 | 60.495392 | 35.504506 |

seed 2026，权重 `anchor_lab/runs/R2_2026/model-iter-15000.pth`，使用权重内嵌的 [R2 配置](runs/R2_2026/config.json)。Human3.6M 训练 S1、S6、S7、S8、S9，验证 S11，测试 S5。15 个动作各 256 个样本，mean 聚合、legacy32_fill、单帧 MPJPE、动作等权平均。以下单线程 CPU 命令在仓库根目录执行。

~~~powershell
$env:PYTHONPATH=(Resolve-Path .runtime_fd).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
Set-Location anchor_lab
E:/miniconda/envs/pdanet/python.exe -X faulthandler -u -B exps/fd_simlpe_h36m/test.py --model-pth runs/R2_2026/model-iter-15000.pth --split test --data-root ../data --device cpu --output final_test_backup_2026-12-26_R2_2026_step15000.json
~~~

## 16:13 复查 · C2_2026 第 15,000 步

**该版 S5 前四时点平均为 35.017932 mm，较初版降低 0.966787 mm。** [本次原始 JSON](final_test_backup_2026-12-26_C2_2026_step15000.json)

本轮新增的 S11 八时点均值为 C1 56.567898、C2 55.490565、D 55.729379 mm。六组可用权重中，C2_2026 第 15,000 步的 S11 为 55.49056548230292 mm，比原 D_2026 第 10,000 步的 56.73900428097307 mm 降低 1.248439 mm，因此按相同协议补测。S5 未参与选择。

| S5 MPJPE（mm） | 80 ms | 160 ms | 320 ms | 400 ms | 四时点平均 |
|---|---:|---:|---:|---:|---:|
| D_2026 · 10000 | 10.089114 | 23.050969 | 49.392038 | 61.406756 | 35.984719 |
| C2_2026 · 15000 | 9.811792 | 22.348054 | 48.120941 | 59.790943 | **35.017932** |

seed 2026，权重 `anchor_lab/runs/C2_2026/model-iter-15000.pth`，使用权重内嵌的 [C2 配置](runs/C2_2026/config.json)。Human3.6M 训练划分为 S1、S6、S7、S8、S9，验证 S11，测试 S5。15 个动作各 256 个样本，mean 聚合、legacy32_fill、单帧误差、动作等权。以下命令从仓库根目录执行。

~~~powershell
$env:PYTHONPATH=(Resolve-Path .runtime_fd).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
Set-Location anchor_lab
E:/miniconda/envs/pdanet/python.exe -X faulthandler -u -B exps/fd_simlpe_h36m/test.py --model-pth runs/C2_2026/model-iter-15000.pth --split test --data-root ../data --device cpu --output final_test_backup_2026-12-26_C2_2026_step15000.json
~~~

## 初版保底结果 · Human3.6M S5 测试已完成

**80、160、320、400 ms 的 MPJPE 算术平均值为 35.984719 mm**，由原始未舍入数值计算。[原始 JSON](final_test_backup_2026-12-26_D_2026_step10000.json)

| 预测时长（ms） | 80 | 160 | 320 | 400 | 560 | 720 | 880 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S5 MPJPE（mm） | 10.089114 | 23.050969 | 49.392038 | 61.406756 | 81.891597 | 97.289423 | 109.688528 | 117.293900 |

- 运行 `D_2026`，seed 2026，step 10000，S11 验证八时点平均 56.73900428097307 mm。
- 权重 `anchor_lab/runs/D_2026/model-iter-10000.pth`。配置 [config.json](runs/D_2026/config.json) 由 checkpoint 内嵌配置恢复。选模记录见 [validation-10000.json](runs/D_2026/validation-10000.json)。
- 训练 S1、S6、S7、S8、S9，验证 S11，测试 S5。15 个动作各 256 个样本，共 3,840 个。50 帧输入，10+10+5 滚动预测，25 Hz，batch 32。沿用项目 test.py 默认 mean、legacy32_fill、单帧 MPJPE、动作等权平均。S5 仅用于报告。

从仓库根目录执行的 PowerShell 命令如下。复现时请给新结果指定空闲文件名。

~~~powershell
$env:PYTHONPATH=(Resolve-Path .runtime_fd).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OPENBLAS_NUM_THREADS='1'
Set-Location anchor_lab
E:/miniconda/envs/pdanet/python.exe -X faulthandler -u -B exps/fd_simlpe_h36m/test.py --model-pth runs/D_2026/model-iter-10000.pth --split test --data-root ../data --device cpu --output final_test_backup_2026-12-26_D_2026_step10000.json
~~~

## S11 选模记录

上海时间 12:22 核对了以下 12 份验证记录及其对应的非空权重文件。按八时点 MPJPE 均值（mm）选择 D_2026 第 10,000 步，未使用 S5 选模。

| 运行 | 5,000 步 | 10,000 步 |
|---|---:|---:|
| C1_2026 | 64.903155 | 58.683735 |
| C2_2026 | 61.015612 | 56.922467 |
| D_2026 | 59.595234 | **56.739004** |
| R1_2026 | 64.014167 | 57.287228 |
| R2_2026 | 60.415366 | 57.293412 |
| R3_2026 | 60.498212 | 57.040295 |

## 执行记录

**已恢复。** 保留默认 CUDA 可见性、指定 CPU 单线程，并设置上方环境变量后，原测试脚本以退出码 0 完成。没有改动模型或测试协议。Git HTTPS 推送遇到 `Empty reply from server` 和 `Connection was reset`，HTTP/1.1 重试连接 443 端口超时，改用 GitHub 连接器提交至 main。

首次单线程 CPU 测试未生成结果。开启 Python faulthandler 再试，Windows 报 `Windows fatal exception: access violation`（-1073741819）。调用链为 test.py 第 43 行构造 FDSiMLPe，lie_plus.py 第 222 行构造 MLP，torch/nn/parameter.py 第 39 行创建参数。已通过只读授权核对权重，正在排查 CPU 运行环境。训练 GPU 当时仅余约 265 MiB，测试不使用 GPU 计算。
