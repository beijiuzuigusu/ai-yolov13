"""Train or benchmark YOLOv13-N on the fixed COCO 5k split."""
import csv
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import sys
import time

from offline import ROOT, configure_local_only


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def training_run_name(loss, epochs, imgsz=416):
    base = f"coco5k_n_{imgsz}_e{epochs}_seed0"
    return base if loss == "ciou" else f"{base}_{loss}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-batches", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--loss", choices=("ciou", "diou", "giou"), default="ciou")
    parser.add_argument("--pause-after-epoch", type=int)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.pause_after_epoch is not None and not 1 <= args.pause_after_epoch < args.epochs:
        parser.error("--pause-after-epoch must precede the final epoch")
    if args.evaluate_only and (args.benchmark or args.resume or args.pause_after_epoch is not None):
        parser.error("--evaluate-only requires a finished training run")
    configure_local_only()

    import torch
    import yaml
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.reset_peak_memory_stats()
    dataset = ROOT / "datasets/coco2017_5k_seed0"
    preparation = json.loads((dataset / "preparation_status.json").read_text(encoding="utf-8"))
    if preparation["status"] != "ready":
        raise RuntimeError("Dataset preparation has not finished")
    manifest = json.loads((dataset / "subset_manifest.json").read_text(encoding="utf-8"))
    for filename, expected in (("train5000_seed0.txt", 5000), ("val2017.txt", 5000)):
        images = (dataset / filename).read_text(encoding="utf-8").splitlines()
        if len(images) != expected or len(set(images)) != expected or not all(Path(p).is_file() for p in images):
            raise RuntimeError(f"Invalid data list: {filename}")
    training_names = [Path(p).name for p in (dataset / "train5000_seed0.txt").read_text().splitlines()]
    actual_hash = hashlib.sha256(("\n".join(training_names) + "\n").encode()).hexdigest()
    if actual_hash != manifest["train_list_sha256"]:
        raise RuntimeError("The fixed training subset was changed")

    name = training_run_name(args.loss, args.epochs, args.imgsz)
    if args.benchmark:
        suffix = "" if args.loss == "ciou" else f"_{args.loss}"
        name = f"benchmark_coco5k_b{args.batch}{suffix}"
    project = ROOT / "runs/local_baseline"
    run_dir = project / name
    status_file = run_dir / "run_status.json"
    last = run_dir / "weights/last.pt"
    best = run_dir / "weights/best.pt"
    results_file = run_dir / "results.csv"
    if not (args.benchmark or args.resume or args.evaluate_only) and (last.exists() or results_file.exists()):
        raise RuntimeError("Formal run already has saved progress; use --resume")
    if args.evaluate_only:
        with results_file.open(encoding="utf-8", newline="") as f:
            recorded_epochs = [int(row["epoch"]) for row in csv.DictReader(f)]
        if recorded_epochs != list(range(1, args.epochs + 1)) or not best.is_file():
            raise RuntimeError("Evaluation requires all training epochs and a best checkpoint")
    environment = {
        "python_executable": sys.executable, "python": sys.version,
        "torch": torch.__version__, "torchvision": importlib.metadata.version("torchvision"),
        "ultralytics": ultralytics.__version__, "ultralytics_source": ultralytics.__file__,
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "dataset_yaml": str(dataset / "coco5k.yaml"), "train_images": 5000, "val_images": 5000,
        "subset_sha256": actual_hash, "seed": 0, "epochs": args.epochs,
        "batch": args.batch, "imgsz": args.imgsz, "precision": "FP32",
        "initialization": "random, no pretrained weights", "mode": "benchmark" if args.benchmark else "formal_baseline",
        "offline_training": True, "run_directory": str(run_dir),
        "bbox_iou_loss": args.loss,
    }
    source = ROOT / "repos/yolov13"
    environment["source_sha256"] = {p: hashlib.sha256((source / p).read_bytes()).hexdigest() for p in (
        "ultralytics/utils/loss.py", "ultralytics/utils/tal.py", "ultralytics/nn/modules/block.py",
        "ultralytics/cfg/models/v13/yolov13.yaml")}
    if args.resume or args.evaluate_only:
        original = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
        for key in ("subset_sha256", "source_sha256", "batch", "imgsz", "epochs", "precision"):
            if original[key] != environment[key]:
                raise RuntimeError(f"Resume would change the baseline configuration: {key}")
        if original.get("bbox_iou_loss", "ciou") != args.loss:
            raise RuntimeError("The recorded box loss does not match --loss")
    atomic_json(run_dir / "experiment.json", environment)
    started = time.monotonic()
    epoch_started = started
    batch_ends = []
    batch_in_epoch = 0

    class BenchmarkComplete(Exception):
        pass

    class SegmentComplete(Exception):
        pass

    def report(**fields):
        value = {**environment, **fields, "updated_at_unix": time.time(),
                 "process_elapsed_seconds": round(time.monotonic() - started, 2)}
        atomic_json(status_file, value)

    def on_epoch_start(trainer):
        nonlocal epoch_started, batch_in_epoch
        epoch_started = time.monotonic()
        batch_in_epoch = 0

    def on_batch_end(trainer):
        nonlocal batch_in_epoch
        batch_in_epoch += 1
        if not torch.isfinite(trainer.loss).all():
            raise RuntimeError("Non-finite loss; stopped instead of continuing the baseline")
        if args.benchmark:
            torch.cuda.synchronize()
            batch_ends.append(time.monotonic())
            if len(batch_ends) >= args.benchmark_batches:
                durations = [b - a for a, b in zip(batch_ends[9:-1], batch_ends[10:])]
                mean = statistics.mean(durations)
                result = {**environment, "status": "complete", "warmup_batches": 10,
                          "measured_batches": len(durations), "mean_seconds_per_batch": mean,
                          "median_seconds_per_batch": statistics.median(durations),
                          "estimated_train_seconds_50epochs": mean * math.ceil(5000 / args.batch) * 50,
                          "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20}
                suffix = "" if args.loss == "ciou" else f"_{args.loss}"
                atomic_json(project / f"benchmark_b{args.batch}{suffix}.json", result)
                report(status="benchmark_complete", **{k: v for k, v in result.items()
                                                       if k not in environment and k != "status"})
                print("BENCHMARK_COMPLETE " + json.dumps(result), flush=True)
                raise BenchmarkComplete()
        elif batch_in_epoch % 50 == 0:
            report(status="training", completed_epochs=trainer.epoch,
                   current_epoch=trainer.epoch + 1, batch_in_epoch=batch_in_epoch,
                   batches_per_epoch=len(trainer.train_loader),
                   epoch_elapsed_seconds=round(time.monotonic() - epoch_started, 1),
                   peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1))

    def on_epoch_end(trainer):
        report(status="training", completed_epochs=trainer.epoch + 1,
               epoch_wall_seconds=round(time.monotonic() - epoch_started, 2),
               metrics={k: float(v) for k, v in trainer.metrics.items()},
               peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
               last_checkpoint=str(run_dir / "weights/last.pt"))
        if trainer.epoch + 1 == args.pause_after_epoch:
            report(status="paused", completed_epochs=trainer.epoch + 1, last_checkpoint=str(last))
            raise SegmentComplete()

    if not args.evaluate_only:
        report(status="starting", completed_epochs=0)
        model_path = source / "ultralytics/cfg/models/v13/yolov13n.yaml"
        if args.resume:
            model_path = last
        elif args.loss != "ciou":
            model_path = run_dir / f"yolov13n-{args.loss}.yaml"
            base_yaml = source / "ultralytics/cfg/models/v13/yolov13.yaml"
            model_path.write_text(
                base_yaml.read_text(encoding="utf-8") + f"\nbbox_iou_loss: {args.loss}\n", encoding="utf-8"
            )
        model = YOLO(str(model_path))
        if model.model.yaml.get("bbox_iou_loss", "ciou") != args.loss:
            raise RuntimeError("The model did not load the requested box loss")
        print(f"Box regression IoU: {args.loss.upper()}", flush=True)
        model.add_callback("on_train_epoch_start", on_epoch_start)
        model.add_callback("on_train_batch_end", on_batch_end)
        if not args.benchmark:
            model.add_callback("on_fit_epoch_end", on_epoch_end)
        try:
            model.train(
                data=str(dataset / "coco5k.yaml"), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device="0", workers=0, pretrained=False, resume=args.resume,
                optimizer="SGD", lr0=0.01, momentum=0.9, weight_decay=0.0005,
                seed=0, deterministic=True, patience=0, amp=False, cache=False,
                scale=0.5, mosaic=1.0, mixup=0.0, copy_paste=0.1,
                close_mosaic=10, save=not args.benchmark, save_period=5,
                plots=not args.benchmark, val=not args.benchmark,
                project=str(project), name=name, exist_ok=True,
            )
        except (BenchmarkComplete, SegmentComplete):
            return
        except BaseException as exc:
            report(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        if args.benchmark:
            raise RuntimeError("Benchmark ended before enough batches were measured")

    report(status="final_evaluation", completed_epochs=args.epochs)
    reloaded = YOLO(str(best))
    if reloaded.model.yaml.get("bbox_iou_loss", "ciou") != args.loss:
        raise RuntimeError("Best checkpoint has a different regression loss configuration")
    evaluation = reloaded.val(
        data=str(dataset / "coco5k.yaml"), device="0", imgsz=args.imgsz, batch=args.batch,
        workers=0, conf=0.001, iou=0.7, max_det=300, save_json=True, plots=True,
        project=str(project), name=name + "_val", exist_ok=True,
    )
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ground_truth = COCO(str(dataset / "annotations/instances_val2017.json"))
    prediction_file = Path(evaluation.save_dir) / "predictions.json"
    predictions = json.loads(prediction_file.read_text()) if prediction_file.is_file() else []
    if predictions:
        detections = ground_truth.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = {"images": ground_truth.dataset["images"],
                              "categories": ground_truth.dataset["categories"], "annotations": []}
        detections.createIndex()
    coco = COCOeval(ground_truth, detections, "bbox")
    coco.params.imgIds = sorted(ground_truth.getImgIds())
    coco.evaluate()
    coco.accumulate()
    coco.summarize()
    labels = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L", "AR1", "AR10", "AR100", "AR_S", "AR_M", "AR_L"]
    metrics = {key: round(float(value) * 100, 4) for key, value in zip(labels, coco.stats)}
    atomic_json(run_dir / "coco_metrics.json", metrics)
    report(status="completed", completed_epochs=args.epochs, coco_metrics=metrics,
           best_checkpoint=str(best), total_elapsed_seconds=round(time.monotonic() - started, 1))
    print("FORMAL_BASELINE_COMPLETE " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
