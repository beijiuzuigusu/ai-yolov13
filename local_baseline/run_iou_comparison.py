"""Train and compare CIoU, DIoU and GIoU under the same YOLOv13-N protocol."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from train_coco5k import ROOT, atomic_json, training_run_name


RUNS = ROOT / "runs/local_baseline"
DEFAULT_OUTPUT = RUNS / "iou_loss_comparison"
METRICS = ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")
MODES = ("ciou", "diou", "giou")
MATCHED_PAUSES = (2, 4)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finished_epochs(run, total_epochs):
    results = run / "results.csv"
    if not results.is_file():
        return 0
    with results.open(encoding="utf-8", newline="") as f:
        epochs = [int(row["epoch"]) for row in csv.DictReader(f)]
    if epochs != list(range(1, len(epochs) + 1)) or len(epochs) > total_epochs:
        raise RuntimeError(f"Invalid epoch history in {results}")
    return len(epochs)


def run_loss(mode, total_epochs, output, pauses):
    run = RUNS / training_run_name(mode, total_epochs)
    script = Path(__file__).with_name("train_coco5k.py")
    log_path = output / f"{mode}.log"
    with log_path.open("a", encoding="utf-8") as log:
        while True:
            completed = finished_epochs(run, total_epochs)
            if completed == total_epochs and (run / "coco_metrics.json").is_file():
                return run
            args = [sys.executable, "-u", str(script), "--loss", mode, "--batch", "4",
                    "--epochs", str(total_epochs)]
            if completed == total_epochs:
                args.append("--evaluate-only")
            elif completed:
                args.append("--resume")
            pause = next((epoch for epoch in pauses if completed < epoch), None)
            if pause is not None:
                args.extend(["--pause-after-epoch", str(pause)])
            print(f"{mode.upper()}: {completed}/{total_epochs} epochs saved. Log: {log_path}", flush=True)
            subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            if finished_epochs(run, total_epochs) == completed and not (run / "coco_metrics.json").is_file():
                raise RuntimeError(f"{mode.upper()} stopped without advancing; see {log.name}")


def compare(runs, total_epochs, output, pauses):
    baseline = read_json(runs[0] / "experiment.json")
    reference = read_json(runs[0] / "coco_metrics.json")
    if baseline["epochs"] != total_epochs:
        raise RuntimeError("CIoU baseline does not match the requested epoch count")
    rows = []
    for mode, run in zip(MODES, runs):
        config = read_json(run / "experiment.json")
        for key in ("subset_sha256", "train_images", "val_images", "epochs", "batch", "imgsz",
                    "seed", "precision", "initialization", "torch", "torchvision"):
            if config[key] != baseline[key]:
                raise RuntimeError(f"{mode.upper()} does not match baseline field: {key}")
        if config.get("bbox_iou_loss", "ciou") != mode or finished_epochs(run, total_epochs) != total_epochs:
            raise RuntimeError(f"{mode.upper()} did not complete the requested {total_epochs}-epoch run")
        values = read_json(run / "coco_metrics.json")
        rows.append({"loss": mode.upper(), **{metric: values[metric] for metric in METRICS},
                     "delta_AP_pp": round(values["AP"] - reference["AP"], 4)})
    atomic_json(output / "comparison.json", {
        "evaluation": "COCOeval bbox, full val2017, metrics in percent",
        "protocol": {"epochs": total_epochs, "imgsz": 416, "batch": 4, "seed": 0,
                     "training_subset_sha256": baseline["subset_sha256"],
                     "checkpoint_resume_epochs": [epoch + 1 for epoch in pauses]},
        "results": rows,
    })
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    output = DEFAULT_OUTPUT if args.epochs == 50 else RUNS / f"iou_loss_comparison_e{args.epochs}"
    pauses = tuple(epoch for epoch in MATCHED_PAUSES if epoch < args.epochs)
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    output.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT.mkdir(parents=True, exist_ok=True)
    with (DEFAULT_OUTPUT / "run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("The IoU comparison is already running") from exc
        runs = [run_loss(mode, args.epochs, output, pauses) for mode in MODES]
        compare(runs, args.epochs, output, pauses)


if __name__ == "__main__":
    main()
