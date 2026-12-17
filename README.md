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

## 实验三（方向 B） · YOLOv13-N 边框回归损失

从小组 `main` 的 `746ef34` 出发，沿用上文所列 iMoonLab 版本和 AGPL-3.0 许可证。
在 `repos/yolov13/ultralytics/utils/loss.py` 中增加模型配置项 `bbox_iou_loss`，默认 ciou，可切换 diou 或 giou。
只改变边框回归损失中的 IoU 项。标签分配、DFL、分类损失和推理结构沿用原实现。
实验入口放在 `local_baseline/`，运行输出在 `runs/local_baseline/`。

### 复现步骤

在仓库根目录运行。原环境为 Windows、Python 3.10.20、RTX 3050 Ti Laptop、CUDA 12.6，
torch 2.14.0+cu126、torchvision 0.29.0+cu126。先安装匹配 GPU 的 PyTorch 和 torchvision，
再安装以下依赖。脚本优先使用仓库中的 Ultralytics 8.3.63。

```shell
python -m pip install -r local_baseline/requirements-local-extra.txt
python local_baseline/prepare_coco5k.py
python local_baseline/run_iou_comparison.py --epochs 100
```

准备程序读取 Ultralytics 的 COCO2017 分割标签包，按文件名排序后用 seed 0 抽取 5,000 张训练图片，
并准备全部 5,000 张 val2017 图片及官方标注。已有本地数据时可改用
`python local_baseline/prepare_coco5k.py --local-only --local-images-root /path/to/coco --labels-archive /path/to/coco2017labels-segments.zip`。
图片根目录下应有 train2017 和 val2017，或将两者放在 images 下。

三组依次训练，分别在第 2、4 轮后保存并续训。中断后重跑同一入口可从已有记录继续。
50 轮预实验可单独用 `--epochs 50` 运行。完整训练后，以下命令会重新加载各组的 best.pt，
核对轮次和实验配置，在完整 val2017 上评估。需保留本次训练的运行目录、权重和数据。
本仓库按约定排除权重，首次复现请先训练。

```shell
python local_baseline/train_coco5k.py --epochs 100 --batch 4 --loss ciou --evaluate-only
python local_baseline/train_coco5k.py --epochs 100 --batch 4 --loss diou --evaluate-only
python local_baseline/train_coco5k.py --epochs 100 --batch 4 --loss giou --evaluate-only
```

最终指标见各组的 `coco_metrics.json`。再次运行对照入口可刷新 `iou_loss_comparison_e100/comparison.csv`。
复现实验时请在启动前记录 `git rev-parse HEAD` 和工作区状态。

[100 轮正式结果](runs/20261202/yolov13n_coco5k_iou_e100/RESULTS.md) · [50 轮预实验](runs/20261130/yolov13n_coco5k_iou_e50/RESULTS.md) · [实验记录表](local_baseline/experiments.csv)
