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

## 实验一（方向 D） · YOLOv13-N Haar 小波池化

从小组 `main` 的 `746ef34` 出发，沿用上文所列 iMoonLab 版本和 AGPL-3.0 许可证。
把第 9 层 HyperACE 里 P3 缩到 P4 的 2×2 平均池化、第 11 层 DownsampleConv 里的 2×2 平均池化，
换成一层完整的二维 Haar 离散小波变换，LL、LH、HL、HH 四个子带都送进后面原有的 1×1 卷积，
卷积的输入通道相应加宽。平均池化等于 LL 的一半，所以高频子带权重取 0 时新模型与原模型一致。
其余各层、层号、训练参数和评测流程与基线 E1 相同。改动只有以下文件，原有模块一行未改，基线 yaml 照常可用。

| 文件（`repos/yolov13/ultralytics/` 下） | 改动 |
| --- | --- |
| `nn/modules/haar.py` | 新增：`haar_dwt`（无可学习参数）、`HaarFuseModule`、`HyperACEHaar`、`DownsampleHaar` |
| `cfg/models/v13/yolov13-haarpool.yaml` | 新增：复制自 `yolov13.yaml`，只把第 9、11 层换成 `HyperACEHaar`、`DownsampleHaar` |
| `nn/modules/__init__.py` | +3 行：导入并导出两个新类 |
| `nn/tasks.py` | +2 行导入；`parse_model` 中处理 HyperACE、DownsampleConv 的两处判断改为同时接受新类 |

YOLOv13-N 参数 2,494,151 → 2,641,607（+5.9%），计算量 6.55 → 6.78 GFLOPs（+3.6%）。

### 复现步骤

在仓库根目录运行。原环境为 Linux 服务器、4 × RTX PRO 6000 Blackwell（sm_120）、Python 3.11、
torch 2.7.1+cu128、torchvision 0.22.1、flash-attn 2.8.3、nvidia-nccl-cu12 2.26.2.post1。
上游 `requirements.txt` 里的 torch 2.2.2 没有 sm_120 的机器码，需先装 CUDA 12.8 版 PyTorch，
再装其余依赖；torch 自带的 NCCL 2.26.2 在 sm_120 上多卡通信会报非法内存访问，需另装 2.26.2.post1。

```shell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
grep -vE '^(torch|torchvision|flash_attn|onnxruntime)' repos/yolov13/requirements.txt > /tmp/requirements-blackwell.txt
python -m pip install -r /tmp/requirements-blackwell.txt pycocotools
python -m pip install -e repos/yolov13
python -m pip install --no-deps nvidia-nccl-cu12==2.26.2.post1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

flash-attn 可选，按 GPU 和 torch 版本另装（原环境用的是 v2.8.3 cu12torch2.7 cp311 官方 wheel）。
三个线程变量只影响速度：设成 4 时数据加载进程里的 OpenBLAS 线程空转，数据加载慢 44% 到 50%。

数据为 COCO 2017（train2017 118,287 张、val2017 5,000 张），标签用 Ultralytics 的多边形分割标签包
（copy_paste 增强需要多边形）。放在 `datasets/coco/` 下，官方标注放在 `datasets/coco/annotations/instances_val2017.json`。
另写一份 `datasets/coco.yaml`，`path` 用绝对路径，`val` 保留为 `val2017.txt`：Ultralytics 只在验证集路径以
`val2017.txt` 结尾时按 COCO 处理，自动保存 `predictions.json` 并调用 pycocotools。仓库自带的
`cfg/datasets/coco.yaml` 写的是 `path: ..datasets/coco`，少一个斜杠，会触发约 27 GB 的自动下载。
训练前把官方 `yolov13n.pt` 放在当前目录，Ultralytics 的 AMP 自检要用它，它不参与训练。

训练和评测（4 卡 DDP，总 batch 256，每卡 64；`device` 换成机器上实际的 GPU 编号）：

```shell
# E2：Haar 池化，从头训练 600 轮
yolo detect train model=yolov13n-haarpool.yaml data=$PWD/datasets/coco.yaml epochs=600 batch=256 imgsz=640 \
  scale=0.5 mosaic=1.0 mixup=0.0 copy_paste=0.1 workers=8 seed=0 deterministic=True patience=0 \
  device=0,1,2,3 project=$PWD/runs name=20261115/yolov13n_haarpool_coco_e600

# E1：基线，只把 model 换成 yolov13n.yaml，name 换成 20261111/yolov13n_coco_e600

# 在完整 val2017 上评测（官方权重、E1、E2 用同一流程，官方权重把 model 换成 yolov13n.pt）
yolo detect val model=runs/20261115/yolov13n_haarpool_coco_e600/weights/best.pt data=$PWD/datasets/coco.yaml \
  batch=32 imgsz=640 conf=0.001 iou=0.7 rect=True save_json=True
```

模型名 `yolov13n-haarpool.yaml` 里 `yolov13` 后面的 `n` 表示规模，会读取 `yolov13-haarpool.yaml`。
没列出的参数都是 Ultralytics 默认值：`optimizer=auto` 选 SGD（lr0 0.01，momentum 0.9，权重衰减按总 batch 缩放为 0.002），
warmup 3 轮，学习率线性降到 0.0001，最后 10 轮关闭 Mosaic，AMP 和 EMA 打开。完整参数见各运行目录的 `args.yaml`。
本仓库按约定排除权重，评测前请先训练。

E1 实际运行时中途改过数据加载线程数、关闭了提前停止，并从第 9、92 轮两次续训；复现时按上面的命令一次跑完即可。
E2 一次跑完，没有续训。消融组 E2-a/b/c 不重新训练：把 E2 的 `best.pt` 中接在 LH、HL、HH 上的 1×1 卷积权重清零，
再用上面的评测命令评测。子带统计和清零评测用的脚本在服务器的 `scripts/` 下，按 `.gitignore` 约定没有入库，
结果见 `subband_analysis.json` 和 E2 的 RESULTS.md。

### 实验记录

AP 各列为 pycocotools 在 val2017 全部 5,000 张上的结果，训练时长为墙钟时间。

| 编号 | 配置 | 改动说明 | 随机种子 | GPU | 训练时长 | AP | AP50 | AP75 | Commit |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| E1 | yolov13n.yaml | 基线，从头训练 600 轮 | 0 | 4 × RTX PRO 6000 | 35.1 h（含 2 次续训） | 41.1 | 57.0 | 44.4 | 代码 `b612df8`，结果 `ac9412f` |
| E2 | yolov13n-haarpool.yaml | 第 9、11 层平均池化换成 Haar DWT | 0 | 4 × RTX PRO 6000 | 39.1 h（约 8 h 为磁盘等待） | 41.3 | 57.2 | 44.5 | 代码 `4dd7795`，结果 `ab35519` |
| E2-a | E2 权重 | 只清零第 9 层高频子带，只评测 | — | — | — | 41.21 | 57.07 | 44.38 | `de21193` |
| E2-b | E2 权重 | 只清零第 11 层高频子带，只评测 | — | — | — | 41.25 | 57.09 | 44.47 | `de21193` |
| E2-c | E2 权重 | 两层高频子带都清零，只评测 | — | — | — | 41.14 | 56.98 | 44.28 | `de21193` |

结论：前期收敛略快，最终精度略有提升。每组只用 seed 0 训练一次。

[600 轮正式结果与子带分析](runs/20261115/yolov13n_haarpool_coco_e600/RESULTS.md) · [基线结果](runs/20261111/yolov13n_coco_e600/RESULTS.md)
