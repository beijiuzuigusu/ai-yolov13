"""Training-only channel-wise distillation for the bundled YOLOv13."""
from contextlib import contextmanager
from datetime import timedelta
import os

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight


PYRAMID = {"p2": (2, None), "p3": (23, 0), "p4": (27, 1), "p5": (31, 2)}
TEACHER_FEATURES = "cwd_teacher_features"


def feature_channels(model, levels):
    head = model.model[-1]
    if not isinstance(head, Detect) or list(head.f) != [23, 27, 31]:
        raise ValueError("Expected the original YOLOv13 Detect head and P3/P4/P5 inputs.")
    if head.stride.tolist() != [8, 16, 32]:
        raise ValueError("Expected YOLOv13 strides of 8, 16 and 32.")
    channels = {}
    for level in levels:
        if level == "p2":
            # Backbone layer 3 downsamples the P2 feature from layer 2.
            channels[level] = model.model[3].conv.in_channels
        else:
            channels[level] = head.cv2[PYRAMID[level][1]][0].conv.in_channels
    return channels


@contextmanager
def capture_features(model, levels):
    features = {}
    hooks = [
        model.model[PYRAMID[level][0]].register_forward_hook(
            lambda _module, _inputs, output, key=level: features.__setitem__(key, output)
        )
        for level in levels
    ]
    try:
        yield features
    finally:
        for hook in hooks:
            hook.remove()


def channelwise_kl(student, teacher, temperature):
    if student.shape != teacher.shape:
        raise ValueError(f"CWD shape mismatch: {student.shape} vs {teacher.shape}")
    student = (student.float().flatten(2) / temperature).log_softmax(dim=-1)
    teacher = (teacher.float().flatten(2) / temperature).log_softmax(dim=-1)
    return F.kl_div(student, teacher, reduction="none", log_target=True).sum(-1).mean() * temperature**2


class CWDStudent(DetectionModel):
    def __init__(self, cfg, nc, levels, teacher_channels, temperature, weight, verbose=False):
        super().__init__(cfg, nc=nc, verbose=verbose)
        self.cwd_temperature = temperature
        self.cwd_weight = weight
        channels = feature_channels(self, levels)
        # Keep the training RNG stream aligned with the plain student after construction.
        with torch.random.fork_rng(devices=[]):
            self.cwd_projectors = nn.ModuleDict({
                level: nn.Conv2d(channels[level], teacher_channels[level], 1, bias=False)
                for level in levels
            })

    def loss(self, batch, preds=None):
        if not self.training:
            detection, items = super().loss(batch, preds)
            # The upstream validator allocates a buffer with the training loss shape.
            return detection, torch.cat((items, items.new_zeros(1)))
        if preds is not None:
            raise ValueError("CWD training needs the student's intermediate features.")

        targets = batch.pop(TEACHER_FEATURES)
        with capture_features(self, self.cwd_projectors) as features:
            detection, items = super().loss(batch)
        # Sum the terms so P4 has the same effective weight in both KD groups.
        kd = sum(
            channelwise_kl(projector(features[level]), targets[level], self.cwd_temperature)
            for level, projector in self.cwd_projectors.items()
        ) * self.cwd_weight
        # YOLO's detection criterion scales its loss by the local batch size.
        return detection + kd * batch["img"].shape[0], torch.cat((items, kd.detach().reshape(1)))


class CWDTrainer(DetectionTrainer):
    def __init__(self, *, cwd_options, **kwargs):
        self.cwd_options = cwd_options
        self.teacher = None
        super().__init__(**kwargs)

    def _setup_ddp(self, world_size):
        if os.environ.get("Y13_DDP_BACKEND") != "gloo":
            return super()._setup_ddp(world_size)
        # Allow host-side collectives on systems with incompatible NCCL builds.
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        self.device = torch.device("cuda", rank)
        torch.distributed.init_process_group(
            backend="gloo", timeout=timedelta(hours=3), rank=rank, world_size=world_size,
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        options = self.cwd_options
        if not options["levels"]:
            return super().get_model(cfg, weights, verbose)
        self.load_teacher(options["teacher"])
        student = CWDStudent(
            cfg, self.data["nc"], options["levels"], feature_channels(self.teacher, options["levels"]),
            options["temperature"], options["weight"], verbose,
        )
        if isinstance(weights, CWDStudent):
            student.load_state_dict(weights.state_dict(), strict=True)
        elif weights is not None:
            if weights.yaml.get("scale") not in (None, "", "n") or weights.names != self.data["names"]:
                raise ValueError("Student initialization must use a YOLOv13-N checkpoint with the same COCO classes.")
            student.model.load_state_dict(weights.model.state_dict(), strict=True)
        return student

    def load_teacher(self, checkpoint):
        self.teacher, _ = attempt_load_one_weight(checkpoint, device=self.device)
        self.teacher.requires_grad_(False).eval()
        if self.teacher.names != self.data["names"]:
            raise ValueError("Teacher and dataset must have the same COCO class order.")
        if self.teacher.yaml.get("scale") not in (None, "", "s"):
            raise ValueError("Expected the official YOLOv13-S teacher.")

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.teacher is not None:
            with torch.no_grad(), capture_features(self.teacher, self.cwd_options["levels"]) as features:
                self.teacher(batch["img"])
            batch[TEACHER_FEATURES] = features
        return batch

    def get_validator(self):
        validator = super().get_validator()
        if self.extra_loss_name:
            self.loss_names = (*self.loss_names, self.extra_loss_name)
        return validator

    @property
    def extra_loss_name(self):
        return "cwd_loss" if self.cwd_options["levels"] else None

    def label_loss_items(self, loss_items=None, prefix="train"):
        items = super().label_loss_items(loss_items, prefix)
        key = f"val/{self.extra_loss_name}"
        if prefix == "val" and self.extra_loss_name:
            if loss_items is None:
                items.remove(key)
            else:
                items.pop(key)
        return items


def save_plain_student(best, destination):
    from dfl_training import LocalizationStudent

    model, checkpoint = attempt_load_one_weight(best)
    if isinstance(model, (CWDStudent, LocalizationStudent)):
        checkpoint.update(model=plain_student(model), ema=None, optimizer=None)
        torch.save(checkpoint, destination)
    else:
        from shutil import copyfile

        copyfile(best, destination)


def plain_student(model):
    plain = DetectionModel(model.yaml, verbose=False)
    plain.load_state_dict({
        name: tensor for name, tensor in model.state_dict().items()
        if not name.startswith("cwd_projectors.")
    }, strict=True)
    plain.names = model.names
    plain.task = "detect"
    return plain.eval().half().requires_grad_(False)


def smoke(teacher_path, device, batch_size, imgsz, amp):
    """Check both variants with synthetic inputs and measure peak GPU allocation."""
    from ultralytics.cfg import get_cfg

    teacher, _ = attempt_load_one_weight(teacher_path, device=device)
    teacher.eval().requires_grad_(False)
    for levels in (["p4", "p5"], ["p4"]):
        torch.cuda.reset_peak_memory_stats(device)
        model = CWDStudent("yolov13n.yaml", 80, levels, feature_channels(teacher, levels), 2.0, 1.0).to(device)
        model.args = get_cfg()
        images = torch.rand(batch_size, 3, imgsz, imgsz, device=device)
        batch = dict(
            img=images, batch_idx=torch.arange(batch_size, device=device),
            cls=torch.zeros(batch_size, 1, device=device),
            bboxes=torch.tensor([0.5, 0.5, 0.25, 0.25], device=device).repeat(batch_size, 1),
        )
        with torch.autocast("cuda", enabled=amp):
            with torch.no_grad(), capture_features(teacher, levels) as features:
                teacher(images)
            loss, items = model({**batch, TEACHER_FEATURES: features})
        loss.backward()
        if not torch.isfinite(items).all() or any(
            parameter.grad is None or not torch.isfinite(parameter.grad).all()
            for parameter in model.cwd_projectors.parameters()
        ):
            raise RuntimeError(f"Nonfinite loss or invalid projector gradients for {levels}")
        model.eval()
        with torch.no_grad():
            _, val_items = model.loss(batch)
        if val_items.shape != items.shape or val_items[-1] != 0:
            raise RuntimeError("Unexpected validation loss shape or distillation contribution.")
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"{'+'.join(levels)}: loss={items.tolist()} peak allocated={peak:.2f} GiB")
        del model, loss, items, val_items, features, batch, images
