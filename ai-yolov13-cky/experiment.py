"""Evaluate YOLOv13 models and run controlled distillation on COCO 2017."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "repos" / "yolov13"
sys.path.insert(0, str(SOURCE))
TEACHER_SHA256 = "cf0fe62e2ef520a63c1e3d380f5771b7ac701b97d07f11a28c314e68618ba072"
OFFICIAL_N_SHA256 = "6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7"
OFFICIAL_REFERENCE = "official_n"
LEVELS = {"baseline": [], "cwd_p4p5": ["p4", "p5"], "cwd_p4": ["p4"]}
LOCALIZATION_PAIR = ("loc_control", "loc_dfl")
ALIGNMENT = "teacher_alignment"
ALIGNMENT_EPOCHS = (0, 1, 3, 10, 20, 30)
VARIANTS = (*LEVELS, *LOCALIZATION_PAIR, ALIGNMENT)
TRAIN_DEFAULTS = dict(
    task="detect", model="yolov13n.yaml", pretrained=False, deterministic=True, patience=0,
    optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.9, weight_decay=0.0005, nbs=64,
    cos_lr=False, warmup_epochs=3.0, close_mosaic=10, scale=0.5, mosaic=1.0, mixup=0.0,
    copy_paste=0.1, amp=True, plots=True, exist_ok=True, save=True,
)
LOCALIZATION_DEFAULTS = dict(mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0,
                             scale=0.1, warmup_epochs=1.0)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE), *args], text=True).strip()


def coco_root(path, require_train=True, require_train_labels=True):
    root = path.expanduser().resolve(strict=True)
    annotations = root / "annotations/instances_val2017.json"
    if not annotations.is_file():
        raise ValueError(f"Missing COCO ground truth: {annotations}")
    splits = [("val2017", 5000)]
    if require_train:
        splits.append(("train2017", 118287))
    for split, expected in splits:
        images = root / "images" / split
        folders = [images]
        if split == "val2017" or require_train_labels:
            folders.append(root / "labels" / split)
        for folder in folders:
            if not folder.is_dir():
                raise ValueError(f"Missing COCO directory: {folder}")
        with os.scandir(images) as entries:
            count = sum(entry.name.lower().endswith(".jpg") for entry in entries)
        if count != expected:
            raise ValueError(f"Expected {expected} JPEGs under {images}, found {count}.")
    return root


def write_dataset_yaml(path, root):
    import yaml

    template = SOURCE / "ultralytics/cfg/datasets/coco.yaml"
    names = yaml.safe_load(template.read_text())["names"]
    # JSON mappings are valid YAML and preserve absolute paths and COCO class order.
    write_json(path, dict(path=str(root), train="images/train2017", val="images/val2017", names=names))


def official_teacher(path):
    path = path.expanduser().resolve(strict=True)
    if digest(path) != TEACHER_SHA256:
        raise ValueError(f"SHA-256 does not match the official iMoonLab yolov13s.pt: {path}")
    return str(path)


def train(args):
    alignment = args.variant == ALIGNMENT
    root = coco_root(args.coco, require_train_labels=not alignment)
    localization = args.variant in LOCALIZATION_PAIR
    defaults = {**TRAIN_DEFAULTS, **LOCALIZATION_DEFAULTS} if localization or alignment else TRAIN_DEFAULTS
    if alignment:
        if (args.epochs, args.imgsz) != (30, 640):
            raise ValueError("Teacher alignment uses a 30-epoch schedule at 640.")
        defaults.update(plots=False, warmup_bias_lr=0.0)
    if args.epochs <= defaults["close_mosaic"]:
        raise ValueError(f"Use more than {defaults['close_mosaic']} epochs for this training schedule.")
    if args.imgsz < 64 or args.imgsz % 32:
        raise ValueError("--imgsz must be a multiple of 32 and at least 64.")
    if args.batch < 1 or args.batch % len(args.device.split(",")) or args.workers < 0:
        raise ValueError("--batch must be a positive multiple of the number of GPUs; --workers must be nonnegative.")

    project = args.project.expanduser().resolve()
    run = project / args.variant
    initialization = None
    previous_project = None
    if args.init is not None:
        checkpoint = args.init.expanduser().resolve(strict=True)
        initialization = {"type": "common", "checkpoint": str(checkpoint), "sha256": digest(checkpoint)}
    elif args.extend_from is not None:
        previous_project = args.extend_from.expanduser().resolve(strict=True)
        previous_run = previous_project / args.variant
        if previous_project == project or not (previous_run / "completed.json").is_file():
            raise ValueError("Extension requires a completed run of the same variant and a new project directory.")
        checkpoint = previous_run / "weights/last.pt"
        initialization = {"type": "extension", "project": str(previous_project),
                          "checkpoint": str(checkpoint), "sha256": digest(checkpoint)}
    settings = {
        "coco": str(root),
        "train": {**defaults, **{
            key: getattr(args, key) for key in ("epochs", "imgsz", "batch", "device", "workers", "seed", "lr0")
        }},
    }
    levels = LEVELS.get(args.variant, [])
    cwd_options = dict(levels=levels, teacher=None, temperature=args.temperature, weight=args.cwd_weight)
    if alignment:
        if not initialization or initialization["type"] != "common" or initialization["sha256"] != OFFICIAL_N_SHA256:
            raise ValueError("Teacher alignment must start from the official YOLOv13-N weights.")
        cwd_options.update(teacher=official_teacher(args.teacher), weight=1.0)
    if localization:
        if not initialization or initialization["type"] != "common" or initialization["sha256"] != OFFICIAL_N_SHA256:
            raise ValueError("Both localization variants must start from --init pointing to the official YOLOv13-N.")
        peer_name = next(name for name in LOCALIZATION_PAIR if name != args.variant)
        peer_manifest = project / peer_name / "experiment.json"
        if peer_manifest.is_file():
            peer = read_json(peer_manifest)
            if peer["settings"] != settings or peer["initialization"]["sha256"] != initialization["sha256"]:
                raise ValueError("Both localization variants must share training settings and initial weights.")
        if args.variant == "loc_dfl":
            cwd_options.update(teacher=official_teacher(args.teacher), weight=args.loc_weight)
    if levels:
        reference = project / OFFICIAL_REFERENCE / "coco_eval/metrics.json"
        if previous_project is not None and not reference.is_file():
            previous = read_json(previous_project / args.variant / "experiment.json")
            reference = Path(previous.get("reference_metrics", previous_project / OFFICIAL_REFERENCE / "coco_eval/metrics.json"))
        if (project / "baseline/completed.json").is_file():
            baseline = read_json(project / "baseline/experiment.json")
            if baseline["settings"] != settings:
                raise ValueError("Use the same COCO root and training settings as this project's baseline.")
        elif reference.is_file():
            metrics = read_json(reference)
            if metrics["coco"] != str(root) or metrics["imgsz"] != args.imgsz:
                raise ValueError("Use the same COCO root and image size as this project's official N evaluation.")
        else:
            raise ValueError("Evaluate official_n or finish baseline training in this project before starting CWD.")
        cwd_options["teacher"] = official_teacher(args.teacher)
        other = project / ("cwd_p4" if args.variant == "cwd_p4p5" else "cwd_p4p5") / "experiment.json"
        if other.is_file():
            peer = read_json(other)
            if peer["settings"] != settings:
                raise ValueError("Use the same training settings for the main run and ablation.")
            peer_init = peer.get("initialization")
            if initialization != peer_init and not (
                initialization and peer_init and initialization["type"] == peer_init["type"] == "extension"
                and initialization["project"] == peer_init["project"]
            ):
                raise ValueError("Use the same initialization checkpoint or extension project for both variants.")
            previous = peer["cwd"]
            for key in ("temperature", "weight"):
                if previous[key] != cwd_options[key]:
                    raise ValueError(f"Use the same CWD {key} for the main run and ablation.")

    spec = dict(settings=settings, cwd=cwd_options, variant=args.variant)
    if localization or alignment:
        spec["export_checkpoint"] = "last"
    if alignment:
        from dfl_training import ALIGNMENT_CONFIDENCE

        spec["alignment"] = dict(
            milestones=list(ALIGNMENT_EPOCHS), teacher_confidence=ALIGNMENT_CONFIDENCE,
            class_weight=1.0, box_weight=1.0, uses_training_labels=False,
        )
    if initialization is not None:
        spec["initialization"] = initialization
    if args.resume:
        previous = read_json(run / "experiment.json")
        if any(previous[key] != value for key, value in spec.items()):
            raise ValueError("Resume requires the original experiment settings and teacher path.")
        if (run / "completed.json").exists():
            raise ValueError(f"Training already completed: {run}")
        if not (run / "weights/last.pt").is_file():
            raise ValueError(f"No resumable weights/last.pt under {run}")
        spec = previous
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_dataset_yaml(run / "coco.yaml", root)
        spec.update(
            commit=git("rev-parse", "HEAD"),
            git_status=git("status", "--short", "--untracked-files=all"),
            script_sha256={name: digest(HERE / name) for name in
                           ("experiment.py", "cwd_training.py", "dfl_training.py")},
            teacher_sha256=TEACHER_SHA256 if cwd_options["teacher"] else None,
            attempts=[],
        )
        if levels and reference.is_file():
            spec["reference_metrics"] = str(reference)

    attempt = dict(started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    spec["attempts"].append(attempt)
    write_json(run / "experiment.json", spec)
    gpu_count = len(args.device.split(","))
    command = [sys.executable]
    if gpu_count > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(gpu_count)]
    command += [str(HERE / "experiment.py"), "_fit", str(run)]
    if args.resume:
        command.append("--resume")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.device, "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"}
    start = time.monotonic()
    with (run / "train.log").open("a") as log:
        process = subprocess.Popen(command, env=env, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
            process.wait()
            raise
        finally:
            attempt.update(seconds=round(time.monotonic() - start, 2), exit_code=process.poll())
            write_json(run / "experiment.json", spec)
    if status:
        raise SystemExit(status)
    if not (run / "weights/student.pt").is_file():
        raise RuntimeError("The training process did not produce weights/student.pt.")
    write_json(run / "completed.json", dict(
        training_seconds=sum(item.get("seconds", 0) for item in spec["attempts"]),
        unrecorded_attempts=sum("seconds" not in item for item in spec["attempts"]),
    ))
    print(f"Training complete: {run / 'weights/student.pt'}")


def fit(run, resume):
    import torch

    from cwd_training import CWDTrainer, save_plain_student
    from dfl_training import AlignmentTrainer, LocalizationTrainer

    if os.environ.get("LOCAL_RANK") is not None:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    spec = read_json(run / "experiment.json")
    alignment = spec["variant"] == ALIGNMENT
    main_rank = int(os.environ.get("RANK", "-1")) in (-1, 0)
    if main_rank and torch.cuda.is_available():
        from ultralytics.nn.modules.block import USE_FLASH_ATTN

        write_json(run / "environment.json", dict(
            python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
            gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            flash_attention=USE_FLASH_ATTN, ddp_backend=os.environ.get("Y13_DDP_BACKEND", "nccl"),
        ))
    options = dict(spec["settings"]["train"], data=str(run / "coco.yaml"), project=str(run.parent), name=run.name)
    if spec.get("initialization"):
        options["pretrained"] = spec["initialization"]["checkpoint"]
    last = run / "weights/last.pt"
    already_finished = False
    if resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        if checkpoint["epoch"] == -1:
            already_finished = len(checkpoint["train_results"]["epoch"]) == options["epochs"]
            if not already_finished:
                raise ValueError("The checkpoint has no optimizer state and cannot resume this schedule.")
        elif alignment and checkpoint["epoch"] + 1 == options["epochs"]:
            already_finished = True
        del checkpoint
        options["resume"] = str(last)
    if not already_finished:
        trainer_class = {ALIGNMENT: AlignmentTrainer, "loc_dfl": LocalizationTrainer}.get(spec["variant"], CWDTrainer)
        trainer = trainer_class(cwd_options=spec["cwd"], overrides=options)
        if alignment and main_rank:
            add_alignment_callbacks(trainer, run, spec)
        trainer.train()
    if main_rank:
        if alignment and already_finished:
            score_alignment_milestones(run, spec, options["epochs"])
        checkpoint = run / "weights" / f"{spec.get('export_checkpoint', 'best')}.pt"
        save_plain_student(checkpoint, run / "weights/student.pt")


def evaluate(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    project = args.project.expanduser().resolve()
    if args.variant == OFFICIAL_REFERENCE:
        if args.coco is None:
            raise ValueError("eval official_n requires --coco.")
        root = coco_root(args.coco, require_train=False)
        weights = args.weights.expanduser().resolve(strict=True)
        if digest(weights) != OFFICIAL_N_SHA256:
            raise ValueError(f"SHA-256 does not match the official iMoonLab yolov13n.pt: {weights}")
        run = project / OFFICIAL_REFERENCE
        run.mkdir(parents=True, exist_ok=True)
        write_dataset_yaml(run / "coco.yaml", root)
        evaluations = [(run, root, weights, 640, git("rev-parse", "HEAD"), "iMoonLab release")]
    else:
        variants = [args.variant]
        if args.variant == "all":
            variants = list(LOCALIZATION_PAIR) if any((project / name).is_dir() for name in LOCALIZATION_PAIR) else list(LEVELS)
            if "baseline" in variants and not (project / "baseline/completed.json").is_file():
                variants.remove("baseline")
        evaluations = []
        for name in variants:
            run = project / name
            if not (run / "completed.json").is_file():
                raise ValueError(f"Training has not completed: {run}")
            spec = read_json(run / "experiment.json")
            settings = spec["settings"]
            evaluations.append((run, Path(settings["coco"]), run / "weights/student.pt",
                                settings["train"]["imgsz"], spec["commit"], "team training"))

    for run, root, weights, imgsz, commit, source in evaluations:
        evaluate_coco_checkpoint(
            run / "coco_eval", run / "coco.yaml", root, weights, imgsz, commit, source,
            device=args.device, batch=args.batch, workers=args.workers, plots=True,
        )


def evaluate_coco_checkpoint(save_dir, data, root, weights, imgsz, commit, source,
                             *, device="", batch=32, workers=8, plots=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics.data.converter import coco80_to_coco91_class
    from ultralytics.models.yolo.detect import DetectionValidator

    class OfficialCOCOValidator(DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.class_map = coco80_to_coco91_class()

        def eval_json(self, stats):
            # Score below with the complete instance annotation set.
            return stats

    annotation_file = root / "annotations/instances_val2017.json"
    annotations = COCO(str(annotation_file))
    ids = set(annotations.getImgIds())
    if len(ids) != 5000:
        raise ValueError("Expected the official 5,000-image COCO val2017 annotations.")
    save_dir.mkdir(parents=True, exist_ok=True)
    report = save_dir / "metrics.json"
    report.unlink(missing_ok=True)
    validator = OfficialCOCOValidator(save_dir=save_dir, args=dict(
        data=str(data), split="val", imgsz=imgsz,
        device=device, batch=batch, workers=workers, rect=True, conf=0.001, iou=0.7,
        max_det=300, half=False, augment=False, save_json=True, plots=plots, verbose=False,
    ))
    (save_dir / "predictions.json").unlink(missing_ok=True)
    validator(model=str(weights))
    seen = [int(Path(file).stem) for file in validator.dataloader.dataset.im_files]
    if len(seen) != 5000 or set(seen) != ids:
        raise ValueError("Evaluated files do not match the official 5,000 COCO val2017 image IDs.")
    predictions = validator.jdict
    if predictions:
        detected = annotations.loadRes(predictions)
    else:
        # loadRes expects at least one result, but zero detections is a valid outcome.
        detected = COCO()
        detected.dataset = {key: annotations.dataset[key] for key in ("images", "categories")}
        detected.dataset["annotations"] = []
        detected.createIndex()
        write_json(save_dir / "predictions.json", [])
    scoring = COCOeval(annotations, detected, "bbox")
    scoring.params.imgIds = sorted(ids)
    scoring.evaluate()
    scoring.accumulate()
    scoring.summarize()
    metrics = dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl"), map(float, scoring.stats[:6])))
    write_json(report, {
        **metrics, "images": len(seen), "commit": commit, "coco": str(root), "weight_source": source,
        "weight_sha256": digest(weights), "annotation_sha256": digest(annotation_file),
        "batch": batch, "device": device,
        "imgsz": imgsz, "half": False, "rect": True,
        "conf": 0.001, "iou": 0.7, "max_det": 300, "speed_ms": validator.speed,
    })
    label = save_dir.parent.name if save_dir.name == "coco_eval" else save_dir.name
    print(label, " ".join(f"{k}={100 * v:.2f}" for k, v in metrics.items()), f"→ {report}")
    return metrics


def score_alignment_milestones(run, spec, through_epoch):
    import torch

    from cwd_training import save_plain_student

    weights_dir = run / "weights"
    rows = []
    for epoch in spec["alignment"]["milestones"]:
        if epoch > through_epoch:
            break
        label = f"epoch{epoch:02d}"
        weights = weights_dir / f"{label}.pt"
        if not weights.is_file():
            if epoch == 0 or epoch != through_epoch:
                raise FileNotFoundError(f"Missing saved milestone: {weights}")
            temporary = weights.with_suffix(".tmp")
            with torch.random.fork_rng(devices=[]):
                save_plain_student(weights_dir / "last.pt", temporary)
            temporary.replace(weights)

        save_dir = run / "coco_eval" / label
        report = save_dir / "metrics.json"
        if report.is_file():
            saved = read_json(report)
            if saved["weight_sha256"] != digest(weights):
                raise ValueError(f"Checkpoint hash does not match its recorded evaluation: {weights}")
        else:
            settings = spec["settings"]
            with torch.random.fork_rng(devices=[]):
                saved = evaluate_coco_checkpoint(
                    save_dir, run / "coco.yaml", Path(settings["coco"]), weights, 640, spec["commit"],
                    "loaded official student" if epoch == 0 else "teacher alignment EMA",
                    workers=settings["train"]["workers"],
                )
        rows.append((epoch, 100 * saved["AP"], 100 * saved["AP50"], 100 * saved["AP75"]))
        if epoch == 0 and abs(rows[0][1] - 41.573861) > 0.05:
            raise RuntimeError(f"Loaded student AP is {rows[0][1]:.3f}; expected 41.57 ± 0.05 before training.")

    temporary = run / "trend.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "AP", "AP50", "AP75", "AP_change_vs_epoch0"))
        for epoch, ap, ap50, ap75 in rows:
            writer.writerow((epoch, f"{ap:.4f}", f"{ap50:.4f}", f"{ap75:.4f}", f"{ap - rows[0][1]:+.4f}"))
    temporary.replace(run / "trend.csv")


def add_alignment_callbacks(trainer, run, spec):
    import torch

    from cwd_training import plain_student

    def score_start(state):
        weights = state.wdir / "epoch00.pt"
        if state.start_epoch == 0 and not weights.is_file():
            temporary = weights.with_suffix(".tmp")
            with torch.random.fork_rng(devices=[]):
                torch.save({"model": plain_student(state.ema.ema)}, temporary)
            temporary.replace(weights)
        score_alignment_milestones(run, spec, state.start_epoch)

    def score_saved(state):
        epoch = state.epoch + 1
        if epoch in spec["alignment"]["milestones"]:
            score_alignment_milestones(run, spec, epoch)

    trainer.add_callback("on_train_start", score_start)
    trainer.add_callback("on_model_save", score_saved)


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite number greater than zero.")
    return number


def gpu_ids(value):
    if not re.fullmatch(r"\d+(,\d+)*", value) or len(set(value.split(","))) != len(value.split(",")):
        raise argparse.ArgumentTypeError("Use distinct GPU indices such as 0 or 0,1,2,3.")
    return value


def smoke(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    import torch

    from cwd_training import smoke as check_backward

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment.")
    check_backward(official_teacher(args.teacher), torch.device("cuda:0"), args.batch, args.imgsz, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("train")
    launch.add_argument("variant", choices=VARIANTS)
    launch.add_argument("--coco", type=Path, required=True)
    launch.add_argument("--project", type=Path, default=HERE / "runs/coco640-e600")
    launch.add_argument("--device", type=gpu_ids, default="0,1,2,3")
    launch.add_argument("--batch", type=int, default=256)
    launch.add_argument("--workers", type=int, default=8)
    launch.add_argument("--epochs", type=int, default=600)
    launch.add_argument("--imgsz", type=int, default=640)
    launch.add_argument("--seed", type=int, default=0)
    launch.add_argument("--lr0", type=positive_float, default=TRAIN_DEFAULTS["lr0"])
    initialization = launch.add_mutually_exclusive_group()
    initialization.add_argument("--init", type=Path, help="load the common pretrained YOLOv13-N checkpoint")
    initialization.add_argument("--extend-from", type=Path, help="start a new schedule from the prior variant's last.pt")
    launch.add_argument("--teacher", type=Path, default=HERE / "weights/yolov13s.pt")
    launch.add_argument("--cwd-weight", type=positive_float, default=1.0)
    launch.add_argument("--loc-weight", type=positive_float, default=0.15)
    launch.add_argument("--temperature", type=positive_float, default=2.0)
    launch.add_argument("--resume", action="store_true")

    val = commands.add_parser("eval")
    val.add_argument("variant", choices=[*VARIANTS, OFFICIAL_REFERENCE, "all"])
    val.add_argument("--coco", type=Path, help="COCO root for official_n evaluation")
    val.add_argument("--weights", type=Path, default=HERE / "weights/yolov13n.pt", help="official_n checkpoint")
    val.add_argument("--project", type=Path, default=HERE / "runs/coco640-e600")
    val.add_argument("--device", type=gpu_ids, default="0")
    val.add_argument("--batch", type=int, default=32)
    val.add_argument("--workers", type=int, default=8)

    check = commands.add_parser("smoke", help="check both CWD variants on one GPU using synthetic inputs")
    check.add_argument("--teacher", type=Path, default=HERE / "weights/yolov13s.pt")
    check.add_argument("--device", type=gpu_ids, default="0")
    check.add_argument("--batch", type=int, default=2)
    check.add_argument("--imgsz", type=int, default=640)

    worker = commands.add_parser("_fit")
    worker.add_argument("run", type=Path)
    worker.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "eval":
        if "," in args.device or args.batch < 1 or args.workers < 0:
            parser.error("eval requires one GPU, a positive batch size and nonnegative workers.")
        evaluate(args)
    elif args.command == "smoke":
        if "," in args.device or args.batch < 1 or args.imgsz < 64 or args.imgsz % 32:
            parser.error("smoke requires one GPU, a positive batch size and imgsz >= 64 divisible by 32.")
        smoke(args)
    else:
        fit(args.run, args.resume)


if __name__ == "__main__":
    main()
