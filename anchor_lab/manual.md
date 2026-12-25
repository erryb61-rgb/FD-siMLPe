# FD-siMLPe 三分支实验｜两套改进方案与跨机器执行手册

修订日期 2026-12-25 · 适用本项目 2026-12 版源码 · Windows PowerShell / Linux Bash · UTF-8

**交接时带走本文件、项目的 `lib/` 和 `exps/` 源码，以及有权使用的 H36M 文本数据。** 本文件包含安装器、两套模型及实验入口。无需旧机器盘符、历史对话、旧补丁、旧配置、旧权重或已有 runs。单独一份 Markdown 无法替代项目基础源码和数据。所有命令先在包含本文件、lib 和 exps 的项目根目录执行。按顺序运行至相应阶段，任一步失败就停下排查。附录由部署命令自动提取，勿逐段粘贴。

## 1　迁移与部署

推荐将项目复制到新的可写目录。只需复制 Python 源码，保持包层级。先检查下列路径。

~~~text
项目根目录/
  FD-siMLPe_三分支方案_实现规格_20261222.md
  lib/models/{fd_simlpe,fd_dynamics,lie_plus,hybrid}.py
  lib/{datasets,geometry,losses,utils}/  以及 lib/gcn.py
  exps/baseline_h36m/mlp.py
  exps/fd_simlpe_h36m/{config,common,train,evaluate,test}.py
  data/h3.6m/{S1,S6,S7,S8,S9,S11,S5}/walking_1.txt 等
~~~

可用 `data/h36m` 或直接含受试者目录的路径。训练使用 S1、S6、S7、S8、S9，验证使用 S11，每批正式训练结束后读取 S5。每人 15 个动作，每个动作 2 个文本文件。外部数据盘在 check、pilot、train、diagnose、all 命令末尾都追加 `--data "完整数据目录"`，路径可含空格。输出自动写入新实验目录。

### 1.1　准备 Python

历史机器使用 Python 3.10、PyTorch 2.1.0+cu121。已有兼容环境可直接检查依赖。新机器可用已安装的 Conda 创建独立环境，先确认 NVIDIA 驱动与目标 PyTorch 构建兼容。以下选项二选一，CPU 适合功能验证。

~~~sh
conda create -n fd-anchor python=3.10 pip -y
conda activate fd-anchor
python -m pip install numpy==1.26.4 scipy==1.11.4 six==1.16.0 einops==0.8.2 easydict==1.13
~~~

GPU 历史环境

~~~sh
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
~~~

CPU 环境

~~~sh
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
~~~

~~~sh
python -c "import sys,torch,numpy,scipy,six,einops,easydict; print(sys.executable,torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.device_count())"
~~~

新显卡若不支持历史构建，请使用支持该硬件的 PyTorch 环境，并在同机重新训练 D。离线机器可从本地 wheel 库安装对应依赖。不要把原机器的虚拟环境目录直接拷贝过来。

### 1.2　一次生成独立实验副本

以下命令执行本文件附录 A。安装器只复制 lib、exps 中的 Python 文件，按唯一源码位置应用改动，进行语法检查，成功才创建 `anchor_lab/`。原源码、权重、数据均保持原状。运行前请确认本文来自可信来源，保留原文件名和附录标记。

~~~sh
python -c "import sys,pathlib; p=pathlib.Path(sys.argv[1]); s=p.read_text(encoding='utf-8-sig'); exec(compile(s.split('~~~python installer'+chr(10),1)[1].split(chr(10)+'~~~',1)[0],str(p),'exec'))" "FD-siMLPe_三分支方案_实现规格_20261222.md"
~~~

看到 `READY` 后再进入实验目录。已有实验副本时直接进入该目录，勿重复安装。需要新版本时换用新项目副本。

~~~sh
cd anchor_lab
python anchor.py check
python anchor.py smoke D R1 R2 R3 R4 C1 C2 C3 C4
~~~

`check` 检查训练和验证文件、设备分配和基线配置。默认自动选设备，指定 GPU 时追加 `--device cuda:0`。不要使用 Python 的 -O 模式，以免关闭断言。smoke 无需数据，使用合成输入，逐个验证同权重 5、10、25 帧输出等价、3 次反传更新、新参数梯度、骨长、内存保存重载以及关闭辅助模块后的输出差异。应逐项看到 PASS。零初始化只保证初始函数等价，无法承诺训练后精度。

### 1.3　真实数据冒烟

~~~sh
python anchor.py pilot R4 C4
~~~

每项 batch=4、累计1次、40步，结束后跑完整 S11 并写入 `runs/pilot_R4_2026/` 和 `runs/pilot_C4_2026/`。检查 status.json 为 completed、model-iter-40.pth 可见、validation-40.json 中 8 个误差有限，train.jsonl 中新增指标随训练发生变化。完整 S11 可能比40步训练更耗时。按需把其他候选名加入 pilot。冒烟成绩不参与排名。

## 2　实验设计与代码行为

**统一基线 D** 复用原 dual 的几何 b1、速度 b2、各自 K=4 假设、可学习标量融合和骨长投影。三分支指研究设计，R 保留整个 dual 再加两条修正路径，C 复用 b2 并在完整版本加入加速度供体。两套实验互斥。首轮全部从头训练，不混入预训练或额外微调预算。

数据预处理将全局平移和根旋转清零。22 个可观测关节构成含 5 个局部根、17 条骨段的森林。root_delta 表示相对最后观测位置的局部锚点变化。先诊断漂移来源，再决定哪类修正值得继续。观测50帧、25 Hz、每次最多预测10帧，验证按10+10+5重编码，三段都使用最初观测估计的骨长。

### 2.1　方案一 AnchorResidual-G｜几何残差修正

| 编号 | 实际启用的路径 | 对照问题 |
|---|---|---|
| R1 | 趋势支，修正5个局部根 | 锚点修正能否减少漂移 |
| R2 | 细化支，修正17条骨段方向 | 局部姿态修正能否改善末端预测 |
| R3 | 两支并用，各自一个动态标量门 | 联合修正是否优于单支 |
| R4 | 两支并用，各自使用5组动态门 | 躯干、双臂、双腿是否需要不同幅度 |

- 历史速度保持50帧，直接取正交 DCT 的前5个系数，避免抽帧后的维度不匹配。细化支使用最近10帧的角速度乘 dt 和平滑二阶差分。两路通过独立 MLP 编码，宽度64。
- 每帧条件为 dual 预测相对末帧的66维位移、22维分支距离、22维假设离散度和1维时间，共111维。预测条件停止梯度，保留主预测路径的梯度。离散度为两支各自三轴方差求和、跨支取均值后开方。它与分支分歧仅作为误差线索。
- 两个输出头全零初始化，门偏置 −2。先进行门控，再将局部根平移、骨段修正投影到切平面并用 SO(3) 旋转，最后按观测骨长重建。损失增加 0.001 × 修正前后 XYZ 的平均欧氏距离，以米为单位。原 b1、b2 的 WTA 保留。
- 时间输入为 (段偏移+段内帧号)/25，偏移为0、10、20。默认10帧训练只见前段时间，后段属于外推。另设 --roll 对照，检查这一限制。门值无需单调。
- 关注 trend_gate、fine_gate、root_mm、rotation_rad、correction_mm。若门值非零而实际修正接近零，先查新增参数梯度和目标误差分布，再考虑调低正则。不要同时改动多个因素。

### 2.2　方案二 AnchorCond-B｜有界条件调制

| 编号 | 几何骨段 γ | 局部锚点 γ | 加速度 β |
|---|---|---|---|
| C1 | 开 | 关 | 关 |
| C2 | 关 | 开 | 关 |
| C3 | 开 | 开 | 关 |
| C4 | 开 | 开 | 开 |

速度 b2 只运行一次。取其输出头之前的204维系数特征，IDCT 后截取未来 H 帧，停止条件路径梯度，经 204→64 的适配器产生 γ。b2 自身的预测损失和融合梯度继续有效。加速度支直接编码50帧平滑加速度，仅在 C4 输出 β。

~~~text
controls       [B,4,H,17,3]     gamma_edge [B,1,H,17,1]
root_delta     [B,4,H, 5,3]     gamma_root [B,1,H, 5,1]
beta_fraction  [B,1,H,17,3]     H = 10 或 5
gamma = 0.2 × tanh(raw_gamma)
beta_fraction = 0.1 × tanh(raw_beta)
controls_new = (controls × (1 + gamma_edge) + RMS × beta_fraction) × edge_valid
root_new = root_delta × (1 + gamma_root)
~~~

RMS 取当前样本各骨段原始 controls 在假设、时间、坐标维的均方根，停止梯度。三个调制头按启用情况零初始化，4个假设共享调制。根变量在恢复尺度前调制。保留原 prior、prior_lambda_min、切平面投影、递推与融合。调制后重新应用有效骨段掩码。无需复制递推函数。

观察 edge_gamma、root_gamma、beta_fraction 的平均绝对值及 b1_variance。β 日志为相对系数。残差变大不能单独证明改进。若 γ 长期贴近0.2或假设方差显著下降，结合 S11 和同种子 D 判断是否继续。C4 对 C3 只增加加速度路径。

## 3　每批最多6组并行训练，整批完成后测试 S5

### 3.1　一条命令运行正式实验

在 anchor_lab 目录执行。默认使用可见 GPU 0 至 5，每组一个进程。运行前确认六个设备可用，各自显存充足，主机内存能容纳六份数据集。只启动一个调度器。以下命令会执行正式训练和 S5 测试。

~~~sh
python anchor.py all --gpus 0,1,2,3,4,5
~~~

| 批次 | 并行训练任务 | 训练结束后的动作 |
|---|---|---|
| 第1批 | D、R1、R2、C1、C2、R3，种子2026 | 等6组全部完成，并行测试这6组的 S5 |
| 第2批 | R4、C3、C4，种子2026 | 等3组全部完成，并行测试这3组的 S5 |
| 第3批 | D 和胜出模型各跑304、888两个种子 | 等4组全部完成，并行测试这4组的 S5，汇总 S11 |

共13组正式训练和13次 S5 评估。第2批结束后才能从8个候选中确定胜者，因此初筛尾批和确认批分别运行，不用重复任务凑足6组。每批的 S5 全部成功后才启动下一批。40步 pilot 和合成 smoke 不计入正式批次。

**设备分配**　--gpus 按任务顺序指定逻辑设备号，受 CUDA_VISIBLE_DEVICES 影响。若只有4张卡且前两张卡的显存足以各跑两组，可显式指定 --gpus 0,1,2,3,0,1。不会自动超额分配。若显存不足，可用下节 train 命令自行拆小批次。设备不足时调度器会在启动前报错。

**选模规则**　每组只按 S11 的 best.json 取一个 checkpoint，所有正式组都测 S5，包括 D 和未达标组。8个候选按种子2026的 S11 八时点均值从低到高选一个，平局按 R1 至 R4、C1 至 C4 顺序取首个。53.6 mm 仅作验收目标。S5 只用于报告，不参与调参、选择种子或决定后续批次。反复查看测试集后据此调整方案会影响独立评估。

### 3.2　按需手动分批与可选滚动实验

已运行 all 时无需重复运行下面的普通训练命令。train 按输入顺序每6组切一批，最后不足6组照常训练和测试。默认种子2026。下面第一行可完成两批初筛，随后用 report 查看 S11。手动确认时也可重新运行 all，调度器会核验并跳过已有完整结果，再自动执行确认批。

~~~sh
python anchor.py train D R1 R2 C1 C2 R3 R4 C3 C4 --gpus 0,1,2,3,4,5
python anchor.py report
~~~

可选滚动实验单独写入 runs_roll/。下例为两组并行对照，同样在批后测试两组 S5。采用10+10+5目标，前30k步将回灌预测概率从接近0提升至1，按帧数汇总修正正则与诊断。不要混用两种训练协议的结果。

~~~sh
python anchor.py smoke D R4 --roll
python anchor.py train D R4 --gpus 0,1 --roll
python anchor.py report R4 --roll
~~~

### 3.3　结果、失败处理与续跑

每组的 train 和 S5 控制台日志分别在 runs/编号_种子.train.log 和 runs/编号_种子.S5.log，测试结果在对应运行目录的 S5.json、S5.txt。S5.json 保存 checkpoint、种子配置与8时点 MPJPE，控制台打印均值。report 仅汇总 S11 全部、前4和后4时点误差及相对同种子 D 的差值，负值表示改善。协议为 legacy32_fill，按15个动作等权平均。

任一训练失败时等待同批其他进程结束，停止该批测试和后续批次。若测试失败，停止下一批。先排查日志，按第4节恢复中断训练，确认无其他调度器或训练进程仍在运行，再重跑原命令。已完成且配置一致的训练、匹配最佳权重的已有 S5.json 会复用。损坏或不匹配的文件须先核实并归档，不会覆盖。换数据集或改源码须新建实验副本。

验收时检查胜出模型种子2026和三种子 S11 均值均不超过53.6 mm，至少2个种子优于对应 D，后4时点平均配对差小于0。另查短时损失、骨长、各动作误差、参数量、耗时和显存。这些条件不阻止批后 S5。

### 3.4　基线诊断

D 完成后可单独运行以下 S11 诊断。

~~~sh
python anchor.py diagnose
~~~

训练使用 Adam，35,000 次更新，初始学习率 3e-4，第30,000步后降为 1e-5，batch 32 × 梯度累计8，num_workers=0，每5,000步验证。沿用 xyz + velocity + 0.1 × 两分支 WTA，默认不开额外长时加权。历史 S11 的 D 在种子2026、304、888分别为54.111、53.733、53.796 mm，均值53.880 mm。历史数值仅供核对，配对比较使用新机器同配置的 D。

diagnose 只读取本次 D 最佳权重和 S11。打印4行，每行对应80、160、320、400、560、720、880、1000 ms。D0 保留预测，D1 替换为真实局部根，D2 替换为真实骨段方向，D3 仅替换子节点属于原关节12至15的躯干骨段方向。替换发生在完整预测之后，不回灌真值。先核对 D0 与对应 validation 文件，比较后三行相对 D0 的变化。各项相互影响，不能相加或作为可实现收益。

## 4　产物、续训与排错

| 情况 | 操作 |
|---|---|
| 安装报路径、匹配次数或语法错误 | 确认从项目根目录运行，使用本项目包含 acceleration_features、双支与滚动训练逻辑的源码版本。不要跳过唯一匹配校验 |
| check 找不到数据 | 指向含 S1 等目录的根路径，检查大小写及 walking_1.txt 等文件名。训练时同样传 --data |
| 环境报 utils、einops 或 scipy 缺失 | 检查解释器、lib/utils 和依赖。使用 anchor.py 入口或脚本路径，不要单独运行模型模块 |
| 运行名冲突 | 配置 runs/编号_种子.json 与同名目录均受保护。已完成项用 report，失败项先查 status.json 和控制台。新实验使用独立副本 |
| 训练中断 | 先核对当前源码与 checkpoint 的 source_sha256、实际迭代和输出路径。只从同一实验最新完整 checkpoint 续训，保持原路径和 num_workers=0 |
| 换机续训 | 原训练器把输出目录存成绝对路径。无法还原原输出路径时不要强行 --resume。可整目录迁移做汇总、诊断和批后测试，或在新路径从头复现实验 |
| 资源不足 | 检查 CUDA 设备号，先跑 CPU smoke。正式调整 batch/累计次数时在附录 C 生成的 anchor.py 中同步修改全部对照并记录差异 |

同机续训示例，仅适用于该目录已完成第15,000步且没有更晚有效快照的情况。只加载可信项目生成的权重。

~~~sh
python exps/fd_simlpe_h36m/train.py --resume runs/R4_2026/model-iter-15000.pth --device cuda:0
~~~

交接时保存 manual.md、anchor.py、完整实验源码、每个运行目录的 config.json、environment.json、source/、train.jsonl、status.json、best.json、validation-*.json 及最佳和最新 checkpoint。最佳 checkpoint 名称以 best.json 为准。一并保存各组 S5.json、S5.txt 和批次日志。汇报时列出种子、训练协议、8时点误差、均值、相对 D 的差值、参数量和耗时。本文中的新结构和超参数为待验证设计，不预填实验成绩。

---

## 附录 A　部署程序

~~~python installer
from pathlib import Path
import ast, sys, re, shutil, tempfile, json

root = Path.cwd()
doc = Path(sys.argv[1]).read_text(encoding='utf-8-sig')
dest = root/'anchor_lab'
if dest.exists():
    raise SystemExit('anchor_lab exists; reuse it or choose a fresh project copy')
files = {p.relative_to(root).as_posix(): p.read_text(encoding='utf-8-sig')
         for d in ('lib','exps') for p in (root/d).rglob('*.py')}
for name, body in re.findall(r'^~~~python file=([\w./]+)\n(.*?)^~~~$', doc, re.M | re.S):
    if name not in ('lib/models/fd_anchor.py','anchor.py') or name in files:
        raise ValueError(name)
    files[name] = body
assert all(k in files for k in ('lib/models/fd_anchor.py','anchor.py'))
lie = 'lib/models/lie_plus.py'
fd = 'lib/models/fd_simlpe.py'
loss = 'lib/losses/fd_losses.py'
train = 'exps/fd_simlpe_h36m/train.py'
ev = 'exps/fd_simlpe_h36m/evaluate.py'

def change(path, old, new):
    n = files[path].count(old)
    if n != 1:
        raise ValueError((path, old, n))
    files[path] = files[path].replace(old, new)

mark = "        if config.get('triple_branch', False):"
change(fd, mark, """        if config.get('anchor'):
            from lib.models.fd_anchor import Anchor
            self.dual = Anchor(config, self.skeleton, dct_matrix(config['input_length']))
            return
""" + mark)
mark = "        velocity = encoded['velocity_features']"
change(lie, mark, "        capture = encoded.get('capture')\n"+mark)
mark = '        return torch.matmul(self.dct.T, self.motion_fc_out(x.transpose(1,2)))[:, :horizon]'
change(lie, mark, """        if capture is not None:
            capture.append(self.dct.T[:horizon] @ x.detach().transpose(1,2))
""" + mark)
old = """    def forward(self, x_obs, horizon, observed_context=None):
        from lib.models.fd_simlpe import project_bone_lengths
        encoded = self.encoder(x_obs, observed_context)
        out1 = self.b1(encoded, horizon)
        out2 = self.b2(dict(encoded, velocity_features=velocity_features(x_obs)), horizon)"""
change(lie, old, """    def forward(self, x_obs, horizon, observed_context=None, condition=None):
        from lib.models.fd_simlpe import project_bone_lengths
        encoded = self.encoder(x_obs, observed_context)
        if condition is None:
            out1 = self.b1(encoded, horizon)
            out2 = self.b2(dict(encoded, velocity_features=velocity_features(x_obs)), horizon)
        else:
            capture = []
            out2 = self.b2(dict(encoded, velocity_features=velocity_features(x_obs), capture=capture), horizon)
            film = condition(capture[0], x_obs, horizon)
            out1 = self.b1(dict(encoded, film=film), horizon)""")
mark = '        aux = dict(fusion_weight=w.squeeze())'
change(lie, mark, mark+"""
        if condition is not None:
            for key, val in zip(('edge_gamma','root_gamma','beta_fraction'), film):
                if val is not None:
                    aux[key] = val.detach().abs().mean()
            aux['b1_variance'] = out1['aux']['hypothesis_variance'].detach().mean()""")
mark = '    controls = controls * mask[:, None, None, :, None]'
change(lie, mark, """    ge, gr, beta = encoded.get('film', (None, None, None))
    if beta is not None:
        rms = controls.detach().square().mean((1,2,4), keepdim=True).sqrt()
    if ge is not None:
        controls = controls * (1+ge)
    if beta is not None:
        controls = controls + rms*beta
""" + mark)
mark = '    root_delta = out[..., 3*model.k:].reshape(b*n, horizon, model.r, 3)'
change(lie, mark, mark+"""
    if gr is not None:
        root_delta = (root_delta.reshape(b,n,horizon,model.r,3)*(1+gr)).flatten(0,1)""")
mark = "        if 'xyz_plain' in outputs:"
change(loss, mark, """        if 'anchor_penalty' in outputs:
            total = total + config.get('lambda_delta', .001)*outputs['anchor_penalty']
""" + mark)
mark = "        parts = dict(xyz=xyz, velocity=vel, branch_wta=branch_wta, total=total)"
change(loss, mark, mark+"""
        if config.get('anchor'):
            parts.update({k:v for k,v in outputs['aux'].items() if k != 'fusion_weight'})""")
mark = '    predictions, segment_branches, gate_weights = [], [], []'
change(train, mark, mark+'\n    penalties, stats = [], {}')
mark = "        predictions.append(pred)"
change(train, mark, mark+"""
        if 'anchor_penalty' in result:
            penalties.append(result['anchor_penalty']*length)
        if config.get('anchor'):
            for key, value in result['aux'].items():
                stats[key] = stats.get(key, 0) + value.detach()*length""")
mark = '    if gate_weights:'
change(train, mark, """    if penalties:
        outputs['anchor_penalty'] = sum(penalties)/offset
    if stats:
        outputs['aux'] = {k:v/offset for k,v in stats.items()}
""" + mark)
mark = "        add('selected22_mpjpe_mm', (pred-selected_gt).norm(dim=-1).mean()*1000)"
change(ev, mark, """        if model.config.get('anchor'):
            for key in aux_list[0]:
                if key != 'fusion_weight':
                    add(key, sum(a[key]*n for a,n in zip(aux_list,(10,10,5)))/25)
""" + mark)
for key in (lie,fd,loss,train,ev,'anchor.py','lib/models/fd_anchor.py'):
    ast.parse(files[key], filename=key)
with tempfile.TemporaryDirectory(dir=root) as tmp:
    stage = Path(tmp)/'stage'
    for name, body in files.items():
        path = stage/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')
    shutil.copyfile(sys.argv[1], stage/'manual.md')
    stage.rename(dest)
print('READY', dest)
~~~

## 附录 B　模型实现

~~~python file=lib/models/fd_anchor.py
import torch
from torch import nn
from torch.nn.functional import normalize
from lib.models.lie_plus import DualBranchLiePlus, velocity_features, acceleration_features
from lib.geometry.so3 import exp_so3, tangent


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Refiner(nn.Module):
    def __init__(self, width, nodes, dynamic, ctx):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(width, ctx), nn.GELU(),
                                     nn.Linear(ctx, ctx), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(ctx + 111, ctx), nn.GELU(),
                                 nn.Linear(ctx, ctx), nn.GELU())
        self.delta = zero(nn.Linear(ctx, nodes * 3))
        self.gate = zero(nn.Linear(ctx, 5 if dynamic else 1))
        nn.init.constant_(self.gate.bias, -2.)

    def forward(self, history, cond, groups):
        z = self.history(history.flatten(1))[:, None].expand(-1, cond.size(1), -1)
        z = self.mix(torch.cat((z, cond), -1))
        gate = self.gate(z).sigmoid()
        if gate.size(-1) == 5:
            gate = gate.index_select(-1, groups)
        return self.delta(z).unflatten(-1, (-1, 3)) * gate[..., None], gate.mean()


class Anchor(DualBranchLiePlus):
    def __init__(self, config, skeleton, dct):
        super().__init__(config, skeleton, dct)
        self.kind = k = config['anchor']
        self.enabled = True
        self.register_buffer('basis', dct.clone())
        self.low = config.get('k_low', 5)
        ctx = config.get('ctx', 64)
        e, r = len(skeleton.edges), len(skeleton.roots)
        assert (e, r) == (17, 5) and 1 <= self.low <= 50
        group = [3]*4 + [4]*4 + [0]*4 + [1]*5 + [2]*5
        self.register_buffer('rg', torch.tensor([group[i] for i in skeleton.roots]))
        self.register_buffer('eg', torch.tensor([group[j] for _, j in skeleton.edges]))
        if k in ('R1','R3','R4'):
            self.trend = Refiner(self.low*66, r, k == 'R4', ctx)
        if k in ('R2','R3','R4'):
            self.fine = Refiner(10*(3*e+66), e, k == 'R4', ctx)
        if k.startswith('C'):
            self.adapter = nn.Sequential(nn.Linear(204, ctx), nn.LayerNorm(ctx), nn.GELU())
            if k != 'C2':
                self.edge = zero(nn.Linear(ctx, e))
            if k != 'C1':
                self.root = zero(nn.Linear(ctx, r))
            if k == 'C4':
                self.acc = nn.Sequential(nn.Linear(50*66, ctx), nn.GELU(),
                                         zero(nn.Linear(ctx, 10*e*3)))

    def forward(self, x_obs, horizon, observed_context=None):
        if not self.enabled:
            return super().forward(x_obs, horizon, observed_context)
        assert 1 <= horizon <= 10
        if self.kind.startswith('C'):
            return super().forward(x_obs, horizon, observed_context, self.condition)
        out = super().forward(x_obs, horizon, observed_context)
        y, ctx = out['xyz'], out['context']
        sk = self.skeleton
        p, c = zip(*sk.edges)
        u = normalize(y[:,:,c] - y[:,:,p], dim=-1, eps=1e-7)
        roots = y[:,:,sk.roots]
        a, b = out['xyz_hypotheses'].detach().unbind(1)
        d = (a-b).norm(dim=-1)
        v = sum(h.detach().var(1, unbiased=False).sum(-1) for h in out['branch_hypotheses'])
        offset = ctx.get('anchor_offset', 0)
        t = (torch.arange(1, horizon+1, device=y.device, dtype=y.dtype)+offset)/25
        cond = torch.cat(((y.detach()-x_obs[:, -1:]).flatten(2), d, (v*.5).sqrt(),
                          t[None,:,None].expand(y.size(0),-1,-1)), -1)
        if hasattr(self, 'trend'):
            low = self.basis[:self.low] @ velocity_features(x_obs)
            dr, g = self.trend(low, cond, self.rg)
            roots = roots + dr
            out['aux']['trend_gate'] = g.detach()
            out['aux']['root_mm'] = dr.detach().norm(dim=-1).mean()*1000
        if hasattr(self, 'fine'):
            omega = self.encoder(x_obs, ctx)['omega'] / self.config['fps']
            hist = torch.cat((omega.flatten(2), acceleration_features(x_obs, True)), -1)
            da, g = self.fine(hist[:, -10:], cond, self.eg)
            da = tangent(da, u) * ctx['edge_valid'][:, None, :, None]
            u = (exp_so3(da) @ u[..., None]).squeeze(-1)
            out['aux']['fine_gate'] = g.detach()
            out['aux']['rotation_rad'] = da.detach().norm(dim=-1).mean()
        out['xyz'] = sk.reconstruct(u, ctx['lengths'], roots)
        out['anchor_penalty'] = (out['xyz']-y).norm(dim=-1).mean()
        out['aux']['correction_mm'] = out['anchor_penalty'].detach()*1000
        out['context'] = dict(ctx, anchor_offset=offset+horizon)
        return out

    def condition(self, feat, x, h):
        z = self.adapter(feat.detach())
        ge = .2*self.edge(z).tanh()[:,None,:,:,None] if hasattr(self,'edge') else None
        gr = .2*self.root(z).tanh()[:,None,:,:,None] if hasattr(self,'root') else None
        beta = None
        if hasattr(self, 'acc'):
            a = acceleration_features(x, True).flatten(1)
            beta = .1*self.acc(a).reshape(len(x),1,10,17,3)[:,:,:h].tanh()
        return ge, gr, beta
~~~

## 附录 C　命令行入口

~~~python file=anchor.py
from pathlib import Path
import argparse, json, sys, subprocess, statistics
base = Path(__file__).resolve().parent
exp = base/'exps/fd_simlpe_h36m'
sys.path.insert(0, str(exp))
from common import seed_all
import torch
from exps.fd_simlpe_h36m.config import DEFAULT, device_name
from lib.models.fd_simlpe import FDSiMLPe, rollout
from lib.losses.fd_losses import fd_loss
from lib.datasets.fd_h36m import annotation_dir, ACTIONS, SPLITS

kinds = 'D R1 R2 R3 R4 C1 C2 C3 C4'.split()
p = argparse.ArgumentParser()
p.add_argument('task', choices=['check','smoke','pilot','train','report','all','diagnose'])
p.add_argument('models', nargs='*', choices=None)
p.add_argument('--seed', type=int, default=2026)
p.add_argument('--device', default='auto')
p.add_argument('--data', type=Path, default=base.parent/'data')
p.add_argument('--roll', action='store_true')
p.add_argument('--gpus')
a = p.parse_args()
if a.task=='all' and (a.models or a.seed!=2026):
    p.error('all uses the predefined model and seed schedule')
if a.task in ('all','train'):
    size = 6 if a.task=='all' else min(6,len(a.models))
    if a.gpus or a.device=='auto':
        ids = [int(i) for i in a.gpus.split(',')] if a.gpus else list(range(size))
        if len(ids)<size or any(i<0 or i>=torch.cuda.device_count() for i in ids):
            p.error('Provide enough valid GPU slots with --gpus')
        devices = [f'cuda:{i}' for i in ids]
    elif size==1:
        devices = [a.device]
    else:
        p.error('Use --gpus for multiple jobs')
if any(k not in kinds for k in a.models) or len(set(a.models)) != len(a.models):
    p.error('Choose distinct names from '+str(kinds))
if a.task in ('train','pilot') and not a.models:
    p.error('Specify model name(s)')
data = a.data.resolve()
runs = base/('runs_roll' if a.roll else 'runs')
device = device_name(a.device)
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def folder(k, seed):
    return runs/f'{k}_{seed}'
def cfg(k):
    c = dict(DEFAULT, mode='lie_plus', dual_branch=True, hidden_dim=204,
             prior_decay_mode='learnable', num_hypotheses=4, fusion='learnable',
             lambda_branch_wta=.1, gcn_every=1, gcn_layers=1,
             branch2_group_nodes=22, branch2_input_dim=66, branch2_c_per_node=9,
             branch2_global=6, seed=a.seed, data_root=str(data), device=device,
             output_dir=str(folder(k,a.seed)), lr_schedule='step', grad_clip='Infinity',
             iterations=35000, lr_drop=30000, learning_rate=.0003, learning_rate_after=.00001,
             batch_size=32, accumulation_steps=8, num_workers=0, save_every=5000)
    if k != 'D':
        c.update(anchor=k, ctx=64, lambda_delta=.001, k_low=5)
    if a.roll:
        c.update(rollout_train=True, train_target_length=25, train_segments=[10,10,5],
                 long_horizon_alpha=0., scheduled_sampling_p_end=30000)
    return c

def completed(k, seed):
    d = folder(k, seed)
    if read(d/'status.json')['state'] != 'completed':
        raise RuntimeError(str(d))
    best = read(d/'best.json')
    score = read(d/f"validation-{best['iteration']}.json")['mpjpe_mm']
    return d/best['checkpoint'], [statistics.mean(v) for v in (score,score[:4],score[4:])]

def report(k):
    rows = []
    for s in (2026,304,888):
        if not (folder(k,s)/'status.json').exists():
            print(k,s,'missing')
            continue
        _, values = completed(k,s)
        _, ref = completed('D',s)
        diff = [x-y for x,y in zip(values,ref)]
        print(k,s,'all/short/long',values,'delta',diff)
        rows.append((values,diff))
    if len(rows) == 3:
        print(k,'mean',statistics.mean(x[0] for x,_ in rows),
              'paired delta',statistics.mean(y[0] for _,y in rows),
              'wins',sum(y[0]<0 for _,y in rows))
    return rows

def smoke(k):
    import io
    from train import training_forward
    seed_all(a.seed)
    c = cfg(k)
    m = FDSiMLPe(c).to(device).eval()
    ref = FDSiMLPe(cfg('D')).to(device).eval()
    state = m.state_dict()
    ref.load_state_dict({key:state[key] for key in ref.state_dict()}, strict=True)
    x = torch.randn(2,50,22,3,device=device)*.15
    target = torch.randn(2,25 if a.roll else 10,22,3,device=device)*.15
    with torch.no_grad():
        for h in (5,10,25):
            y = rollout(m,x,h)[0]
            torch.testing.assert_close(y,rollout(ref,x,h)[0],atol=1e-5,rtol=1e-5)
    opt = torch.optim.Adam(m.parameters(),lr=.0003)
    m.train()
    for i in range(1,4):
        opt.zero_grad(set_to_none=True)
        out = training_forward(m,x,target,c,i)
        loss, _ = fd_loss(out,target,c)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if k != 'D':
            assert any(v.grad is not None and v.grad.abs().sum().item()>0
                       for name,v in m.named_parameters() if name not in ref.state_dict())
        opt.step()
    buf = io.BytesIO()
    torch.save(m.state_dict(),buf)
    buf.seek(0)
    clone = FDSiMLPe(c).to(device).eval()
    clone.load_state_dict(torch.load(buf,map_location=device,weights_only=True))
    with torch.no_grad():
        m.eval()
        y = rollout(m,x,25)[0]
        torch.testing.assert_close(y,rollout(clone,x,25)[0])
        parents, children = zip(*m.skeleton.edges)
        lengths = (x[:,:,children]-x[:,:,parents]).norm(dim=-1).sort(1).values[:,24:25]
        torch.testing.assert_close((y[:,:,children]-y[:,:,parents]).norm(dim=-1),
                                   lengths.expand(-1,25,-1),atol=1e-5,rtol=1e-5)
        if k != 'D':
            m.dual.enabled = False
            assert (y-rollout(m,x,25)[0]).abs().max().item()>0
    print('PASS',k, sum(v.numel() for v in m.parameters()),flush=True)

@torch.no_grad()
def diagnose():
    from lib.datasets.fd_h36m import FDH36M
    from lib.geometry.skeleton import JOINTS
    from torch.nn.functional import normalize
    path,_ = completed('D',a.seed)
    m = FDSiMLPe(cfg('D')).to(device).eval()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    sk = m.skeleton
    pa,ch = zip(*sk.edges)
    trunk = torch.tensor([JOINTS[j] in (12,13,14,15) for j in ch],device=device)
    sums = torch.zeros(15,4,25,dtype=torch.float64)
    count = torch.zeros(15)
    ds = FDH36M(data,'validation',50,25)
    for x,y,ids in torch.utils.data.DataLoader(ds,batch_size=32):
        x,y = x[:,:,JOINTS].to(device),y.to(device)
        gt = y[:,:,JOINTS]
        pred = rollout(m,x,25)[0]
        def dirs(z):
            return normalize(z[:,:,ch]-z[:,:,pa],dim=-1,eps=1e-7)
        u,v = dirs(pred),dirs(gt)
        lengths = (x[:,:,ch]-x[:,:,pa]).norm(dim=-1).sort(1).values[:,24]
        roots = pred[:,:,sk.roots]
        variants = [pred,sk.reconstruct(u,lengths,gt[:,:,sk.roots]),
                    sk.reconstruct(v,lengths,roots),
                    sk.reconstruct(torch.where(trunk[None,None,:,None],v,u),lengths,roots)]
        for i,z in enumerate(variants):
            filled = y.clone()
            filled[:,:,JOINTS] = z
            filled[:,:,[16,20,23,24,28,31]] = filled[:,:,[13,19,22,13,27,30]]
            err = (filled-y).norm(dim=-1).mean(-1)*1000
            sums[:,i].index_add_(0,ids,err.cpu().double())
        count.index_add_(0,ids,torch.ones_like(ids,dtype=count.dtype))
    assert count.min()>0
    values = (sums/count[:,None,None]).mean(0)[:,[1,3,7,9,13,17,21,24]]
    print('D0/D1/D2/D3 (mm)',values.tolist())

def batch(jobs):
    import math
    from concurrent.futures import ThreadPoolExecutor
    if not 1 <= len(jobs) <= 6 or len(set(jobs)) != len(jobs):
        raise ValueError(jobs)
    runs.mkdir(exist_ok=True)
    def worker(item, testing):
        i, (k, seed) = item
        dev = devices[i]
        d = folder(k,seed)
        def launch(cmd, phase):
            with (runs/f'{d.name}.{phase}.log').open('ab') as log:
                print(phase,d.name,dev,flush=True)
                subprocess.run([sys.executable,'-u',*map(str,cmd)],stdout=log,
                               stderr=subprocess.STDOUT,check=True)
        if not testing:
            c = dict(cfg(k),seed=seed,device=dev,output_dir=str(d))
            file = runs/f'{d.name}.json'
            if not d.exists():
                if file.exists() and read(file)!=c:
                    raise ValueError(file)
                if not file.exists():
                    with file.open('x',encoding='utf-8') as f:
                        json.dump(c,f,indent=2)
                launch([exp/'train.py','--config',file],'train')
            saved = read(d/'config.json')
            if any(saved.get(key)!=v for key,v in c.items()
                   if key not in ('device','data_root','output_dir')):
                raise ValueError(f'Config mismatch: {d}')
            ck, scores = completed(k,seed)
            if not ck.is_file() or not all(map(math.isfinite,scores)):
                raise RuntimeError(d)
            return scores[0]
        ck,_ = completed(k,seed)
        result = d/'S5.json'
        if not result.exists():
            launch([exp/'test.py','--model-pth',ck,'--split','test',
                    '--data-root',data,'--device',dev,'--output',result],'S5')
        record = read(result)
        values = record['mpjpe_mm']
        if (record['split']!='test' or Path(record['checkpoint']).name!=ck.name
            or record['iteration']!=read(d/'best.json')['iteration']
            or len(values)!=8 or not all(map(math.isfinite,values))):
            raise ValueError(result)
        print('S5',d.name,statistics.mean(values),flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        scores = list(pool.map(lambda item:worker(item,False),enumerate(jobs)))
        print('All training completed. Starting S5.',flush=True)
        list(pool.map(lambda item:worker(item,True),enumerate(jobs)))
    return dict(zip(jobs,scores))

def schedule():
    if a.task=='train':
        for i in range(0,len(a.models),6):
            batch([(k,a.seed) for k in a.models[i:i+6]])
        return
    scores = {}
    for group in (['D','R1','R2','C1','C2','R3'],['R4','C3','C4']):
        scores.update(batch([(k,2026) for k in group]))
    winner = min(kinds[1:], key=lambda k:scores[k,2026])
    print('S11 winner',winner,scores[winner,2026],flush=True)
    batch([(k,s) for s in (304,888) for k in ('D',winner)])
    report(winner)

if a.task not in ('smoke','report'):
    directory = annotation_dir(data)
    for split in (['train','validation','test'] if a.task in ('all','train') else ['train','validation']):
        for subject in SPLITS[split]:
            for action in ACTIONS:
                for n in (1,2):
                    path = directory/subject/f'{action}_{n}.txt'
                    if not path.is_file():
                        raise FileNotFoundError(path)
if a.task == 'check':
    print(torch.__version__,device,torch.zeros(1,device=device),directory)
    print(json.dumps(cfg('D'),indent=2))
elif a.task == 'smoke':
    for k in a.models or kinds:
        smoke(k)
elif a.task == 'pilot':
    for k in a.models:
        path = runs/f'pilot_{k}_{a.seed}'
        path.parent.mkdir(exist_ok=True)
        c = dict(cfg(k), iterations=40, batch_size=4, accumulation_steps=1,
                 print_every=10, save_every=40, output_dir=str(path))
        file = path.with_suffix('.json')
        with file.open('x',encoding='utf-8') as f:
            json.dump(c,f,indent=2)
        subprocess.run([sys.executable,str(exp/'train.py'),'--config',str(file)],check=True)
        assert read(path/'status.json')['state']=='completed'
        print('PILOT',k,read(path/'best.json'))
elif a.task in ('train','all'):
    schedule()
elif a.task == 'report':
    for k in a.models or kinds:
        report(k)
elif a.task == 'diagnose':
    diagnose()
~~~
