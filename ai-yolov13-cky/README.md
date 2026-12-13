# YOLOv13-N 方向 C 复现

使用同一份官方 YOLOv13-N 初始化，在 COCO 2017 上评估 P4+P5 与仅 P4 的特征蒸馏，并对照双视图定位蒸馏和仅使用人工标注的回归分支微调。官方 N 只做测试，官方 YOLOv13-S 提供教师监督。

[结果报告](report-direction-c/REPORT.md) · [主结果表](report-direction-c/records/main_results.csv) · [过程汇报](report-direction-c/过程汇报.md)

## 环境与数据

请用 Git 克隆完整仓库，进入 `ai-yolov13-cky/` 执行命令。脚本会读取 Git 提交号。脚本使用同一仓库中的 [YOLOv13 源码](../repos/yolov13)。历史实验使用 Python 3.11、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、FlashAttention 2.8.3、四张 CUDA GPU 和 Gloo。安装相互兼容的 CUDA 版 PyTorch、FlashAttention 和 YOLOv13 依赖，并安装 `pycocotools`、`ultralytics-thop`。历史运行的原始参数和代码版本见 [实验记录](report-direction-c/records)。上游依赖文件里的 PyTorch 版本需要与实际 GPU 架构匹配。

`COCO_ROOT` 下需有 `images/train2017`（118,287 张）、`images/val2017`（5,000 张）、对应的 `labels/train2017` 与 `labels/val2017`，以及官方 `annotations/instances_val2017.json`。复现时使用与原实验一致的 `coco2017labels-segments.zip` 标签包（SHA-256 `039d39b6548fa9dbcc1bb84e722953d25ebc04935772805e5d5c7badefcb349b`）。仅评估官方 N 时只需验证分割。COCO 数据集、模型权重和新训练产物各自独立于仓库管理。

```bash
export COCO_ROOT=/path/to/coco
export GPUS=0,1,2,3
export Y13_DDP_BACKEND=gloo
export NO_ALBUMENTATIONS_UPDATE=1
EVAL_GPU=0

mkdir -p weights
curl -fL --retry 3 https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt -o weights/yolov13n.pt
curl -fL --retry 3 https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13s.pt -o weights/yolov13s.pt
```

将 GPU 编号换成机器上实际使用的编号。官方权重由脚本校验 SHA-256。

## 官方 N 测试和 CWD

```bash
CWD_PROJECT=runs/coco640-e30-finetune
python experiment.py eval official_n --coco "$COCO_ROOT" --device "$EVAL_GPU" --project "$CWD_PROJECT"
python experiment.py train cwd_p4p5 --coco "$COCO_ROOT" --device "$GPUS" --batch 256 --epochs 30 --init weights/yolov13n.pt --lr0 0.002 --project "$CWD_PROJECT"
python experiment.py train cwd_p4 --coco "$COCO_ROOT" --device "$GPUS" --batch 256 --epochs 30 --init weights/yolov13n.pt --lr0 0.002 --project "$CWD_PROJECT"
python experiment.py eval all --device "$EVAL_GPU" --project "$CWD_PROJECT"
```

两组 CWD 使用 seed 0，训练 30 轮。评估使用训练验证选中的最佳 EMA 导出权重，保存于 `weights/student.pt`。评估结果见每组的 `coco_eval/metrics.json`，训练曲线见 `results.csv`。同一 CWD 训练中断时，可在原命令上加 `--resume` 使用已有 `last.pt`。

## 双视图定位蒸馏与配对对照

```bash
bash run_flip_paired_e100.sh
```

脚本从官方 N 启动 seed 0 和 seed 1 的两组实验，每组依次完成 10、30、100 轮。初始全局 batch 为 256，输入 640，SGD 初始学习率为 0.0001。第 10、30 轮后，用经过 COCO 评估的 EMA 权重初始化下一阶段，重新建立 SGD，初始学习率取 0.0000109，warmup 为 0。也可通过 `PYTHON`、`WEIGHTS_DIR` 和 `PROJECT` 指定解释器、权重目录及输出目录。默认输出为 `runs/coco640-flip-paired-reproduce`。

每个阶段产生 `config.json`、`train.log`、`results.csv` 和 `coco_eval/epoch*/metrics.json`。已完成阶段可跳过，初始阶段中断后会把残留目录归档再重跑。若某个续训阶段中断，可把这个未完成阶段的目录改名，再以相同配置运行队列。历史 AP 和配置保存在 [主结果表](report-direction-c/records/main_results.csv) 和 [检查点 AP 曲线数据](report-direction-c/records/paired_coco_ap.csv)。
