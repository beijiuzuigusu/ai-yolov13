# ai-yolov13

在 RTX PRO 6000（Blackwell，sm_120）服务器上跑 YOLOv13 的项目仓库。

## 目录

| 路径 | 内容 | 进 git |
| --- | --- | --- |
| `repos/yolov13/` | YOLOv13 代码，取自 [iMoonLab/yolov13](https://github.com/iMoonLab/yolov13) 的 commit `7328994`，没有带上游的提交历史 | 是 |
| `runs/<日期>/` | 按实验日期分目录（如 `runs/20261111/`），放正式训练和评测的结果 | 是，日志和权重除外 |
| `scripts/` | 服务器上的环境安装和数据下载脚本 | 否 |
| `datasets/` | 数据集，COCO 约 20 GB | 否 |

权重（`*.pt` 等）、压缩包和缓存不进 git，规则见 `.gitignore`。GitHub 拒收超过 100 MB 的单个文件。

## 环境

服务器上的 conda 环境 `yolov13`：Python 3.11、torch 2.7.1+cu128、flash-attn 2.8.3，`repos/yolov13` 以可编辑方式安装。训练 COCO 时用 `data=~/workspace/ai-yolov13/datasets/coco.yaml`。

## 小组协作

- `main` 放大家共用的基线：原版 YOLOv13 和训练配置。每人从 `main` 拉自己的分支改进网络，改进不直接推到 `main`。
- 改网络时尽量只加新文件：新模块写在 `repos/yolov13/ultralytics/nn/modules/` 下自己的新文件里，模型结构复制一份 `repos/yolov13/ultralytics/cfg/models/v13/yolov13.yaml` 改名后再改，不直接改 `block.py` 这类公共文件。这样和别人重叠的只有 `nn/tasks.py`、`nn/modules/__init__.py` 里注册新模块的几行。
- 共用部分有更新时改在 `main` 上，各人再把 `main` 合进自己的分支。
- 每人用自己的克隆和 GitHub 账号，不要几个人在同一个目录里切分支。

## 许可证

`repos/yolov13/` 的代码来自 iMoonLab/yolov13（基于 Ultralytics），使用 AGPL-3.0 许可证，见 `repos/yolov13/LICENSE`。

## 实验二（方向 C） · YOLOv13-N 知识蒸馏

从小组 `main` 的 `746ef34` 出发，沿用上文所列 iMoonLab 版本和 AGPL-3.0 许可证。
学生从 iMoonLab 官方 YOLOv13-N 权重初始化，教师为冻结的官方 YOLOv13-S，只在训练时提供监督。
`repos/yolov13/` 下的源码没有改动：蒸馏通过继承 Ultralytics 的 `DetectionTrainer` 和 `DetectionModel` 实现，
训练时增加的投影层不进入导出权重，部署和评测使用的仍是普通 YOLOv13-N。实验入口和全部记录放在 `ai-yolov13-cky/`。

| 文件（`ai-yolov13-cky/` 下） | 作用 |
| --- | --- |
| `experiment.py` | 入口：官方权重评测，P4+P5 与仅 P4 的通道蒸馏（CWD）训练和评测；校验官方权重 SHA-256，记录 commit 和脚本哈希 |
| `cwd_training.py` | CWD 训练器：1×1 投影匹配通道，每个通道在空间位置上归一化后计算 KL 散度，温度 2 |
| `dfl_training.py` | 定位蒸馏用的边框分布 KL 损失和教师输出对齐 |
| `screen_direction_c.py` | 双视图定位蒸馏与无蒸馏对照：只更新检测头框回归分支 `cv2`，固定 BN；`--extend` 接着上一阶段训练 |
| `run_flip_paired_e100.sh` | 双视图配对实验队列：seed 0、1 两组，各依次训练 10、30、100 轮 |
| `report-direction-c/` | 结果报告、各组指标 JSON、`config.json` 与 `results.csv`、过程汇报 |

### 复现步骤

在 `ai-yolov13-cky/` 目录下运行。原环境为 Linux、4 × RTX PRO 6000 Blackwell、Python 3.11.13、CUDA 12.8，
torch 2.7.1+cu128、torchvision 0.22.1+cu128、FlashAttention 2.8.3，多卡训练用 Gloo 后端。
先安装匹配 GPU 的 PyTorch、FlashAttention 和 YOLOv13 依赖，再安装以下依赖。
脚本通过 `sys.path` 使用同一仓库 `repos/yolov13` 中的源码，并读取 Git 提交号，因此请完整克隆仓库。

```shell
cd ai-yolov13-cky
python -m pip install pycocotools ultralytics-thop
export COCO_ROOT=/path/to/coco GPUS=0,1,2,3 Y13_DDP_BACKEND=gloo NO_ALBUMENTATIONS_UPDATE=1
EVAL_GPU=0
mkdir -p weights
curl -fL --retry 3 https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt -o weights/yolov13n.pt
curl -fL --retry 3 https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13s.pt -o weights/yolov13s.pt
```

`COCO_ROOT` 下应有 `images/train2017`（118,287 张）、`images/val2017`（5,000 张）、对应的 `labels/train2017` 和
`labels/val2017`，以及官方 `annotations/instances_val2017.json`。标签用 Ultralytics 的 `coco2017labels-segments.zip`
（SHA-256 `039d39b6548fa9dbcc1bb84e722953d25ebc04935772805e5d5c7badefcb349b`）。只评测官方 N 时只需验证集。
`GPUS` 换成机器上实际的 GPU 编号；两份官方权重由脚本校验 SHA-256，不一致时报错。

```shell
# 官方 N 评测，P4+P5 CWD（E3-1）和仅 P4 CWD（E3-2）：全网更新，30 轮，总 batch 256，lr0 0.002，seed 0
CWD_PROJECT=runs/coco640-e30-finetune
python experiment.py eval official_n --coco "$COCO_ROOT" --device "$EVAL_GPU" --project "$CWD_PROJECT"
python experiment.py train cwd_p4p5 --coco "$COCO_ROOT" --device "$GPUS" --batch 256 --epochs 30 --init weights/yolov13n.pt --lr0 0.002 --project "$CWD_PROJECT"
python experiment.py train cwd_p4 --coco "$COCO_ROOT" --device "$GPUS" --batch 256 --epochs 30 --init weights/yolov13n.pt --lr0 0.002 --project "$CWD_PROJECT"

# 双视图定位蒸馏（E3-3）与无蒸馏对照（E3-4）：seed 0、1，各 10、30、100 轮
bash run_flip_paired_e100.sh
```

CWD 两组温度 2，每层系数 1，P4+P5 组两层损失相加；训练结束后导出最佳 EMA 权重 `weights/student.pt`。
双视图队列从官方 N 出发，输入 640，总 batch 256，首阶段 SGD 初始学习率 1×10⁻⁴；第 10、30 轮后用评测过的 EMA 权重
开始下一阶段，重建 SGD，初始学习率 1.09×10⁻⁵，不做 warmup。蒸馏组把每张训练图和它的水平翻转图分别送入教师，
翻转结果映射回原坐标并交换左右边的边框分布后取平均，在教师框更准的正样本位置加入温度 2、系数 1 的边框分布 KL 损失；
对照组只用标注框。可用 `PYTHON`、`WEIGHTS_DIR`、`PROJECT` 指定解释器、权重目录和输出目录，
默认输出到 `runs/coco640-flip-paired-reproduce`。

CWD 训练中断时，在原命令后加 `--resume` 从已有 `last.pt` 继续。双视图队列会跳过已完成的阶段；
首阶段中断时自动把残留目录归档后重跑，续训阶段中断时把这个未完成阶段的目录改名，再以相同配置重跑队列。
本仓库按约定排除权重和运行目录，首次复现请先训练。训练完成后，以下命令只做评测：

```shell
python experiment.py eval all --device "$EVAL_GPU" --project "$CWD_PROJECT"
```

评测在完整 val2017 上进行：输入 640，FP32，矩形批处理，置信度阈值 0.001，NMS IoU 0.7，每张图最多 300 个框，
AP 由 pycocotools 计算。CWD 的指标在每组 `coco_eval/metrics.json`，双视图各阶段的指标在 `coco_eval/epoch*/metrics.json`，
训练曲线在 `results.csv`。脚本会把 `git rev-parse HEAD`、脚本和权重的 SHA-256 写入每组的 `config.json` 或
`experiment.json`；复现时请保持工作区干净。

### 实验记录

AP 各列为 pycocotools 在 val2017 全部 5,000 张上的结果。训练时长取 `results.csv` 的 time 列，E3-3、E3-4 为三个阶段之和。
历史运行时代码所在的提交为 `cf76678`，脚本和全部记录归档在本分支的 `4b59cef`。

| 编号 | 配置 | 改动说明 | 随机种子 | GPU | 训练时长 | AP | AP50 | AP75 | Commit |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| R0 | 官方 YOLOv13-N | 起点，只评测 | — | — | — | 41.5739 | 57.7976 | 45.0646 | — |
| E3-1 | 官方 N 初始化，教师官方 S | P4+P5 CWD，全网更新 30 轮，取最佳 EMA | 0 | 4 × RTX PRO 6000 | 1.8 h | 40.9684 | 57.1713 | 44.3633 | 运行 `cf76678`，归档 `4b59cef` |
| E3-2 | 同 E3-1 | 消融：只蒸馏 P4 | 0 | 4 × RTX PRO 6000 | 1.9 h | 41.0734 | 57.1992 | 44.5060 | 同 E3-1 |
| E3-3 | 官方 N 初始化，教师官方 S | 双视图定位蒸馏，只更新 `cv2`，BN 固定，100 轮末轮 | 0 / 1 | 4 × RTX PRO 6000 | 5.5 h / 5.6 h | 41.6093 / 41.6062 | 57.7770 / 57.7750 | 45.2105 / 45.2248 | 同 E3-1 |
| E3-4 | 官方 N 初始化 | 对照：同 E3-3 但不加教师信号 | 0 / 1 | 4 × RTX PRO 6000 | 3.8 h / 3.8 h | 41.6223 / 41.6331 | 57.7846 / 57.7826 | 45.2196 / 45.2090 | 同 E3-1 |

结论：两种 CWD 都低于官方 N 起点，仅 P4 比 P4+P5 高 0.1050 AP；只调回归头能守住官方 N 的 AP，
两个种子在第 10、30、100 轮都是无蒸馏对照更高，第 100 轮分别高 0.0130 和 0.0269 AP，未观察到双视图蒸馏的收益。

[结果报告](ai-yolov13-cky/report-direction-c/REPORT.md) · [主结果表](ai-yolov13-cky/report-direction-c/records/main_results.csv) · [检查点 AP 曲线数据](ai-yolov13-cky/report-direction-c/records/paired_coco_ap.csv) · [过程汇报](ai-yolov13-cky/report-direction-c/过程汇报.md) · [运行说明（原版）](ai-yolov13-cky/README.md)
