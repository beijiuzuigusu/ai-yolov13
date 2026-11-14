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
