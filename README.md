# Theo-CL · 有限记忆下的持续学习信赖域

给定新任务需要达到的学习收益，旧任务最少要承担多少损失？本项目研究不同的历史表示、约束目标和更新规则如何改变可实现的学习收益。跨块曲率压缩是其中一种历史表示。训练时使用的二次代价与离线核对的真实旧任务损失分别报告。

**[实验 17 · 过滤后响应的删行校准](results/17/README.md)**　最小改动组的第一层响应估计误差从 38.78% 降到 2.12%，但相对实验 14 的预测均值组，平均旧交叉熵增量高 0.00100，最终准确率低 0.066 个百分点。四组匹配同一标量的结果表明，估计精度与长期保留需要分别检验。

**[实验 16 · 输入二阶矩不确定性与真实旧损害](results/16/README.md)**　输入二阶矩的最坏代价覆盖了全部 675 条记录的输入替换代价。按任务取平均时，最终代理均值达到真实留出 KL 的 21.8 倍，平均旧交叉熵增量比同半径各向同性对照高 0.02467，比实验 14 的原均值组高 0.03742。等值方向对照也在三个种子上优于自适应方向。

**[实验 15 · 历史代价误差分解与分组约束](results/15/README.md)**　将 300 张统计图分成两半，保护较大代价相对取均值只在一个种子降低了最坏损害，三个种子的最终准确率均下降。合并估计时，参与统计和未参与统计的训练子集之间的 KL 差约占代理净低估的 65.1%，有限位移项占 28.2%。不同项的大小由同一实际轨迹分解得到，尚不能解释为独立因果贡献。

**[实验 14 · 十任务预测分布保护](results/14/README.md)**　预测均值校正将最终留出准确率从 95.268% 提高到 95.962%，平均遗忘从 2.157 降至 1.352 个百分点，训练时间约为基础训练的 3.45 倍。累计最坏相对单步最坏的真实最大损害在两个种子上降低、一个种子上升。累计代理接近相等时，实际预测偏移仍可能相差数倍。

**[实验 13 · 逐区块分解真实旧损失](results/13/README.md)**　在第 2 项训练中，原方案 810 次校正的 781 次在写回当下就增加了第一项留出损失。将锚点梯度改用完整训练集估计未解决问题。去掉锚点一次项后，第一项损失增量从 0.15849 降到 0.00668，接近基础训练的 0.00772。这里只检验了前两项。

**[实验 12 · 保持当前训练损失的连续校正](results/12/README.md)**　同一 A300 训练方案下，基础训练、平均保护和最坏保护的学后准确率均在 97.1% 以上，最终留出准确率分别为 95.27%、80.80% 和 82.72%。两种保护每次都通过局部代理检查，第二项结束时已经出现额外遗忘。报告区分了校正的即时影响和后续训练的变化。

**[实验 11 · 同等实际学习收益下的候选选择](results/11/README.md)**　固定同一网络状态、参数更新范数和当前训练批实际交叉熵下降。损失代理相对层响应代理，使最坏旧损失与有限候选最优值之间的平均差距缩小 56.8%。按平均或最大损失代理选出的更新在 135 个状态中全部相同。结果评价一次选择，不代表长期训练收益。

**[实验 09 · 匹配历史样本的同模型对照](results/09/README.md)**　每项用相同的 300 张训练图估计历史统计。三个种子上，固定单步二次惩罚、完整样本矩的多锚点累计约束、SGP 共享头适配与 GPM 的最终准确率分别为 95.27%、94.57%、94.14% 和 93.56%。累计版相对 GPM 的配对差值区间跨零。

**[实验 10 · 受保护分量的轨迹干预](results/10/README.md)**　按[局部判据](docs/center.md)移除分量，相对等次数的窗口内打乱组最终低 6.38 个百分点。两组移除能量不同。未干预时近半数建议能降低局部代价，27 个完整阶段的代理净变化仍全部为正。

**[实验 08 · 逐层累计变化约束与自适应信赖域](results/08/README.md)**

在同一 MLP 上完成十项 Permuted MNIST 后，三个种子的平均测试准确率为组合版 **95.44%**、仅逐层约束 **95.23%**、GPM **93.56%**。组合版比 GPM 平均高 1.89 个百分点，训练耗时约为其 26 倍。组合版相对仅逐层约束的增益区间跨零。报告包含学习曲线、逐种子差值、真实旧损失与计算成本。

[小数据实验报告](results/README.md) · [同模型 EWC 对照](results/03/README.md) · [固定协议与指标](docs/protocol.md) · [本地验收记录](docs/validation.md) · [研究路线](docs/research.md)

[Permuted MNIST 线性模型](results/04/README.md) · [多层网络 GPM 对照](results/05/README.md) · [全网曲率的计算和适用范围](docs/curvature.md)

[全网两块信赖域与 GPM 的同卡比较](results/06/README.md) · [沿实际参数位移核对全网 Hessian、GGN 和代理误差](results/07/README.md)

## 快速运行

在仓库根目录执行。已配置好 `.venv` 时可直接从第二段开始。新环境使用 Python 3.12。小数据对照使用 scikit-learn 自带的 Digits。以下训练都只需 CPU。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

```sh
# 数学、递推、回归测试与独立多起点核验
timeout -k 10 600 .venv/bin/python -m unittest discover -s tests
timeout -k 10 600 .venv/bin/python -m unittest tests.extended

# 导出两种子的验收结果
timeout -k 10 600 .venv/bin/python run.py 00
```

`00` 覆盖全部六种方法，输出路径为 `outputs/00/<时间>/`。从 `summary.json` 看总表，从 `trajectory.csv` 看每个任务的学习和遗忘，从 `anchors.csv` 看同一历史状态下各候选的实际代价与收益。运行记录不覆盖旧目录。

以下命令复现[两组实验结果](results/README.md)。`01` 为原预实验 0–19，`02` 为复核组 20–219。二者分别汇总，验收组不参与统计。

```sh
timeout -k 10 600 .venv/bin/python run.py 01
timeout -k 10 600 .venv/bin/python run.py 02

# 另跑共享线性模型的 EWC 与无历史保护对照，按种子与归档结果配对
timeout -k 10 600 .venv/bin/python compare.py
```

### Permuted MNIST

首次运行从 Keras 公开镜像下载 MNIST。两组实验分别在组内统一模型、损失和划分，跨组分开解读。实验 04 是可精确求解的线性模型，实验 05 在两层隐藏层均采用 GPM，单独替换分类头的约束。

```sh
timeout -k 10 1200 .venv/bin/python -u scale.py
timeout -k 10 1380 .venv/bin/python -u train.py
```

可选的全网曲率检查还需 PyTorch。使用装有 PyTorch 和本项目依赖的 Python，执行 `python probe.py outputs/05/<本次运行时间戳>`。输入为训练时自动保存在该目录的首任务模型，输出为 `probe.json`。探针在训练外独立运行。

### CUDA 上的全网实验

[实验 06](results/06/plan.md)使用单张可见的 CUDA 卡。另建 Python 3.12 环境，使用 PyTorch 2.7.1+cu128、NumPy 1.26.4、SciPy 1.14.1 和 scikit-learn 1.5.2。下面的命令假设已选好唯一可见的设备。先完成小网络独立核验，再启动主实验。

```sh
timeout -k 10 80 python -u check.py
timeout -k 15 6900 python -u engine.py
```

使用全新 `outputs/06` 目录。程序在每条轨迹结束后写出独立记录，中断重启会沿用已完成的同配置轨迹。重启需要扣除首次运行以来已经耗费的时间。最后聚合为 `seeds.csv`、`stages.csv`、`trajectory.csv` 和 `summary.json`。三种方法训练同一个网络，每种方法都从该种子的相同初始化出发。首项权重单独核对，评估不参与训练。GPU 负责优化、曲率乘积及投影，缩减矩阵的分解、基的选择及离线评估部分使用 CPU。

保留实验 06 本地首任务锚点和种子表。随后可独立复现[实验 07 的误差分解](results/07/README.md#复核)和[实验 08 的逐层约束消融](results/08/README.md#复现)。实验 08 的[训练入口](next.py)调用[逐层投影](theo_cl/drift.py)，并在 `outputs/08/` 保存结果。

## 方法和代码

以当前任务开始时的参数为原点，在线保存 $\theta,b,c$ 和压缩曲率 $M$。新任务沿累计位移 $x$ 更新，满足

$$
\min_x\ x^\top F x + 2g^\top x
\quad\text{s.t.}\quad c + 2b^\top x + x^\top M x \leq B.
$$

- [geometry.py](theo_cl/geometry.py) 实现约束求解、最坏可实现下降比例 $\rho$、上界 $\Phi$ 和零偏移时的最小秩。
- [compression.py](theo_cl/compression.py) 实现白化跨块分解、半正定上界、中心修正和全局谱对照。持久状态按三角区和低秩因子存储，求解时临时展开。
- [online.py](theo_cl/online.py) 实现锚点递推和固定秩选择。训练接口仅接收当前任务的二次目标与历史状态。
- [sketch.py](theo_cl/sketch.py) 实现联合 GGN 乘积、块内残差处理、跨块压缩和投影。[engine.py](engine.py) 负责三条训练分支和配对汇总。[check.py](check.py) 独立核对可显式构造的小矩阵。
- [digits.py](theo_cl/digits.py) 负责划分、训练和事后审计。[run.py](run.py) 读取[配置](configs/protocol.json)，输出逐种子记录、配对区间和同点诊断。本地 `reference/` 保留原稿与原脚本，未随实验发布。回归测试默认可用归档结果，训练无需任何附件。

### 接入另一个二次目标

每一项任务写成 $L(\theta)=\theta^\top F\theta-2z^\top\theta+\mathrm{const}$，其中 $F$ 对称正定。下面的 `objectives` 是依次提供当前任务 $(F,z)$ 的迭代器。

```python
from theo_cl import History, Policy

state = History.start(64, Policy("choose", split=32, rank=4, budget=0.05))
for F, z in objectives:
    state = state.fit(F, z)
theta = state.theta
```

若已有优化器给出相对任务起点的建议累计位移 $v$，可用 `state.solve(P, -P @ v)` 在正定度量 $P$ 下投影。任务内始终使用同一份起点状态。任务完成后仅调用一次 `state.append(u, F, h)`，其中 $u$ 为最终累计位移，$F,h$ 分别是新锚点处局部二次模型的半 Hessian 和半梯度。该接口不自动估计非线性网络的曲率或近似误差。

## 证据边界

本次[200 种子复核](results/02/summary.json)中，始终修正和按 $\rho$ 选择相对静态方案的平均准确率差分别为 **−0.025、−0.013 个百分点**，两个配对区间都跨零。全局低秩对照的均值还略高。同点诊断显示，115 次选择修正中有 49 次让下一任务的训练损失下降更多。

原六种对照比较历史二次模型的存储方式。[补充实验](results/03/README.md)在同一线性模型上加入了 EWC 和只学当前任务的对照。在同一 MLP 上，[三种子全网实验](results/06/README.md)中自适应版学后平均 97.38%，最终只剩 53.78%，GPM 最终为 93.56%。训练使用联合 GGN 的方向近似。沿第一项到第二项的[实际更新审计](results/07/README.md)显示，方向近似和有限位移都低估了损失。完整 Hessian 乘积用于事后诊断。理论首创性仍待核查。
