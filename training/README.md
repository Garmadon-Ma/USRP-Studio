# USRP Studio 0.2.13 训练与验证

## 第 1 轮模型

每次启动时，识别页默认使用 assets/models/调制识别 和 assets/models/辐射源识别 各自目录下的 ResNet18_第01轮.npz。两个目录还分别保留原验证集最佳权重，分别为调制第 4 轮和辐射源第 12 轮。选择窗口只切换当前任务的权重。64QAM 星座图额外的残余相位校正只用于显示。

最初训练只保存了最佳权重。使用相同的 Recovered 清单、随机种子、批大小和学习率计划在 A800 复跑至第 1 轮，训练损失、训练和验证准确率均与最初训练日志一致。第 1 轮日志见 `training/epoch1`。每个模型的测试集计数、混淆矩阵和哈希都在权重旁的 JSON 中。

在下方复现步骤中准备好 DATA 和 OUT 后，使用独立输出目录。保留原有的总轮数以复用原学习率计划。

~~~bash
python training/train_resnet18.py "$DATA" "$OUT/epoch1" modulation --epochs 6 --stop-after 1 --batch 1024
python training/train_resnet18.py "$DATA" "$OUT/epoch1" emitter --epochs 12 --stop-after 1 --batch 1024
~~~

## 数据

使用同一个 USRPStudio_Recovered_1024 数据集的 LabVIEW 恢复波形，每段 1024 个复数采样点，400 kS/s、R2、1 米。每段只属于一份录制，按采集编号 01–06、07–08、09–10 划入训练、验证、测试集。使用前检查源记录、编号与哈希。历史原始 IQ 与 MLP 方法保存在 [MLP_BASELINE.md](MLP_BASELINE.md)。

## 录制清单与局限

每对 recovered_real_I.csv 和 recovered_imag_Q.csv 按行组成 complex64。每条录制单独切片，末尾不足 1024 点的余数保存在清单的 tail 字段。原始数据目录中共有 480 对恢复文件。T4 的 16QAM 第 05 次只有两对 original 文件，两对都不使用。T4 的 BPSK 第 06 次保留 16-11-59，排除同一编号的 16-12-35。最终使用 479 条录制，训练、验证和测试分别为 287、96 和 96 条。
 
T5 的 10 条 BPSK 恢复波形与其他发射机有系统性的相位差异。实测双簇方向约 11°，其他发射机接近 90°。模型可能学到接收设置差异。调制识别也可能利用 LabVIEW 已按已知调制进行的恢复处理。这里的准确率只描述此恢复库，不能作为原始未知信号的盲识别性能或纯硬件指纹能力。

recovered_quality.csv 给出每条录制的描述性统计。相对误差按最近的理想符号计算，未拟合增益、定时、相位或频偏。窗口误差超限只作诊断，不能直接判定采集失败。T5 的方向差异使标准 BPSK 参考下的误差偏大。未按模型输出或该误差剔除测试样本。详见数据核查报告。

## ResNet18

两个独立网络都按时间做一维卷积。输入是 I 和 Q 两通道。训练实现使用高度为 1 的张量和 1×K 卷积核，运算仅沿时间轴进行。首层宽度 7、步长 2，最大池化后是四组各两个基本残差块，通道数 64、128、256、512，最后做全局平均池化和线性分类。每个残差块包含两个宽度为 3 的卷积。参数与批归一化统计量保存在 NPZ 中。

- 调制模型只使用 T6 的六种调制，训练、验证和测试分别来自 36、12、12 条录制。每段除以自身复数均方根幅度。
- 辐射源模型使用 BPSK 的 T3–T10 八台发射机。直接输入保存的恢复波形，保留其数值。
- 两个网络都只读取所选单段，不输入文件名、选择栏标签、邻段或人工特征。星座图从连续 16 段每隔 16 点取一个实测符号。
- 仅训练集参与梯度、类别权重与批归一化统计量更新。验证集只用于选择最佳轮次。训练结束后恢复最佳权重，在评估模式下读取测试集。测试按片段统计，JSON 中混淆矩阵行为真实类别、列为预测类别。
- 标签与模型对应关系、训练和评估计数、验证历史、最佳轮次、混淆矩阵、数据清单哈希和权重哈希保存在各模型 JSON 中。Windows 与 Linux 清单可能因换行符不同而产生不同哈希。
- 同一接收机和相近时间的重复录制不能代表跨接收机、跨距离或跨日期泛化。闭集模型无法识别未见设备。置信度为未经校准的 Softmax 输出。

## 复现

在源码目录使用独立训练环境。转换 CSV 另需 PyArrow，实际训练使用 A800、PyTorch 2.6.0+cu124、Python 3.12，训练为 BF16 自动混合精度，验证和测试为 PyTorch 的浮点推理。AdamW、加权交叉熵、批大小 1024、学习率 0.002、余弦衰减，随机种子 1024。不同 GPU 内核可能产生轻微数值差异。使用新的输出目录以保留之前的权重。

~~~bash
ROOT=./data
DATA="$ROOT/USRPStudio_Recovered_1024_reproduction"
python training/prepare_recovered.py "$ROOT" "$DATA" --workers 5
cp "$DATA/manifest.json" "$DATA/all_recovered.json"
python training/select_recovered.py "$DATA/all_recovered.json" "$DATA/manifest.json"
OUT="$DATA/resnet18_reproduction"
export USRP_EAGER_ONLY=1
python training/train_resnet18.py "$DATA" "$OUT" emitter --epochs 12 --batch 1024
python training/train_resnet18.py "$DATA" "$OUT" modulation --epochs 6 --batch 1024
python training/resnet_reference.py "$DATA" "$OUT" emitter "$OUT/ref"
python training/resnet_reference.py "$DATA" "$OUT" modulation "$OUT/ref"
~~~

USRP_EAGER_ONLY 让该进程跳过可选 Triton 编译器，避开服务器旧版 setuptools 的加载错误。桌面运行不需要 PyTorch。部署时将各轮 NPZ 和 JSON 成对放入 assets/models 下的对应任务目录，重命名为 ResNet18_第XX轮 并保留扩展名，验证向量放在 tests/reference。运行以下测试比对 NumPy 与 PyTorch 在各自任务验证录制的首段、中段、末段的输出。

~~~bash
python -m pytest tests/test_segments.py
python training/evaluate.py "$DATA" assets/models
~~~

完整 CPU 测试需要读取全部测试片段，耗时较长。脚本会打印桌面计算结果与 GPU 测试混淆矩阵的差异。

## 0.2.7 测试结果

| 任务 | 训练段数 | 验证段数 | 入选轮次 / 总轮次 | 验证准确率 | 测试正确数 / 总数 | FP32 测试准确率 |
|---|---:|---:|---:|---:|---:|---:|
| 调制识别（T6） | 249,948 | 84,183 | 4 / 6 | 99.9097% | 82,172 / 82,262 | 99.8906% |
| BPSK 辐射源 | 342,969 | 114,985 | 12 / 12 | 99.8661% | 113,537 / 113,775 | 99.7908% |

训练和评估均使用完整划分。仅使用选定的 LabVIEW Recovered 记录。训练结束时的 GPU 测试允许 TF32，结果保存在 accuracy 和 confusion。关闭 TF32 后用原权重复核，结果保存在 fp32_accuracy、fp32_correct 和 fp32_confusion。上表使用复核值。桌面 CPU 全量测试结果保存在 cpu_accuracy 和 cpu_confusion。

在 Python 3.11 或更高版本中执行以下命令检查数据划分、文件哈希和完全相同的跨集合切片。此次结果保存在 audit_result.json。

~~~bash
python training/audit_splits.py "$DATA"
python training/evaluate_fp32.py "$DATA" "$OUT" modulation "$OUT/ref"
python training/evaluate_fp32.py "$DATA" "$OUT" emitter "$OUT/ref"
~~~
