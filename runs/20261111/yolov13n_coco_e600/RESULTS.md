# YOLOv13-N 在 COCO 上从头训练的结果

## 设置

- 代码：`repos/yolov13`（上游 iMoonLab/yolov13，提交 7328994，Ultralytics 8.3.63）
- 硬件和环境：4 张 RTX PRO 6000 Blackwell，DDP；torch 2.7.1+cu128，nvidia-nccl-cu12 2.26.2.post1
- 训练参数与上游 README 一致：`yolov13n.yaml` 从头训练，COCO 2017 train（118,287 张），epochs 600，batch 256（每卡 64），imgsz 640，scale 0.5，mosaic 1.0，mixup 0.0，copy_paste 0.1；其余取 `default.yaml`（optimizer=auto 选了 SGD，lr0 0.01，momentum 0.9，weight_decay 按 batch 缩放为 0.002，warmup 3 epoch，lrf 0.01 线性衰减，close_mosaic 10）
- 训练时间：2026-11-11 14:09 至 2026-11-13 01:15。中途两次停下后从 last.pt 续训，训练参数没有变：epoch 8 后把数据加载的线程数改为 1（只影响速度）；epoch 91 后把 patience 从 100 改为 0，关闭提前停止
- 最好的权重是 epoch 600 的 best.pt（权重不入库）

## COCO val2017 结果

pycocotools 计算，5000 张，imgsz 640，batch 32，rect，conf 0.001，iou 0.7。官方权重用同一流程评测。

| 模型 | AP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|
| 本次训练的 best.pt | **41.1** | 57.0 | 44.4 | 20.7 | 45.3 | 59.4 |
| 官方 yolov13n.pt | 41.6 | 57.8 | 45.1 | 20.7 | 45.6 | 60.3 |
| 论文（README） | 41.6 | 57.8 | 45.1 | – | – | – |

本次训练的 AR：AR1 33.8，AR10 55.8，AR100 61.2，ARs 38.8，ARm 67.7，ARl 80.2。

## mAP50-95 随 epoch 的变化

数据来自 `results.csv`，是训练中 Ultralytics 自带的评测，用的是 EMA 权重。

| epoch | 100 | 200 | 300 | 400 | 500 | 590 | 600 |
|---|---|---|---|---|---|---|---|
| mAP50-95 | 31.8 | 35.8 | 37.9 | 39.1 | 40.3 | 40.8 | 41.0 |
