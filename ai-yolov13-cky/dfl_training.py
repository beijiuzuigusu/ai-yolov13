"""Localization distillation and teacher-only output alignment for YOLOv13."""
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

from cwd_training import CWDTrainer


TEACHER_REGRESSION = "teacher_regression"


def teacher_targets(outputs, bins):
    targets = []
    for raw in outputs:
        # A sigmoid is monotonic, so only the largest class logit needs conversion.
        confidence = raw[:, 4 * bins:].amax(dim=1).float().sigmoid().square()
        targets.append((raw[:, :4 * bins].contiguous(), confidence))
    return targets


def localization_loss(student, teacher, bins, temperature):
    if len(student) != len(teacher):
        raise ValueError("Teacher and student must use the same detection scales.")
    terms = []
    for raw, (target, confidence) in zip(student, teacher):
        batch, _, height, width = target.shape
        logits = raw[:, :4 * bins]
        if logits.shape != target.shape:
            raise ValueError(f"Teacher/student regression shape mismatch: {target.shape}, {logits.shape}")
        shape = (batch, 4, bins, height, width)
        sp = (logits.float().reshape(shape) / temperature).log_softmax(dim=2)
        tp = (target.float().reshape(shape) / temperature).log_softmax(dim=2)
        kl = F.kl_div(sp, tp, log_target=True, reduction="none").sum(dim=2).mean(dim=1)
        terms.append((kl * confidence).sum() / confidence.sum().clamp_min(1e-6))
    return torch.stack(terms).sum() * temperature**2


class LocalizationStudent(DetectionModel):
    def __init__(self, cfg, nc, temperature, weight, verbose):
        super().__init__(cfg, nc=nc, verbose=verbose)
        self.kd_temperature = temperature
        self.kd_weight = weight

    def loss(self, batch, preds=None):
        if not self.training:
            loss, items = super().loss(batch, preds)
            return loss, torch.cat((items, items.new_zeros(1)))

        targets = batch.pop(TEACHER_REGRESSION)
        if preds is None:
            preds = self.forward(batch["img"])
        detection, items = super().loss(batch, preds)
        kd = self.kd_weight * localization_loss(preds, targets, self.model[-1].reg_max, self.kd_temperature)
        return detection + kd * batch["img"].shape[0], torch.cat((items, kd.detach().reshape(1)))


class LocalizationTrainer(CWDTrainer):
    student_class = LocalizationStudent

    @property
    def extra_loss_name(self):
        return "loc_kd_loss"

    def get_model(self, cfg=None, weights=None, verbose=True):
        self.load_teacher(self.cwd_options["teacher"])
        student = self.student_class(
            cfg, self.data["nc"], self.cwd_options["temperature"], self.cwd_options["weight"],
            verbose=verbose,
        )
        if weights is not None:
            student.load_state_dict(weights.state_dict(), strict=True)
        teacher_head, student_head = self.teacher.model[-1], student.model[-1]
        if (teacher_head.reg_max != student_head.reg_max
                or teacher_head.nc != student_head.nc
                or teacher_head.stride.tolist() != student_head.stride.tolist()):
            raise ValueError("Teacher and student detection heads have incompatible strides or output shapes.")
        return student

    def preprocess_batch(self, batch):
        batch = DetectionTrainer.preprocess_batch(self, batch)
        with torch.no_grad():
            _, raw = self.teacher(batch["img"])
            batch[TEACHER_REGRESSION] = teacher_targets(raw, self.teacher.model[-1].reg_max)
        return batch


ALIGNMENT_TARGETS = "alignment_teacher_logits"
ALIGNMENT_CONFIDENCE = 0.25


def alignment_loss(student, teacher, bins, temperature):
    """Match independent class probabilities and the four categorical box distributions."""
    coordinate_channels = 4 * bins
    class_terms, box_terms, weight_terms, counts = [], [], [], []
    locations = 0
    for student_level, teacher_level in zip(student, teacher, strict=True):
        student_raw = student_level.permute(0, 2, 3, 1)
        teacher_raw = teacher_level.permute(0, 2, 3, 1)
        score = teacher_raw[..., coordinate_channels:].amax(dim=-1).float().sigmoid()
        foreground = score >= ALIGNMENT_CONFIDENCE
        weights = score[foreground].square()
        student_logits = student_raw[foreground].float() / temperature
        teacher_logits = teacher_raw[foreground].float() / temperature

        student_cls = student_logits[:, coordinate_channels:]
        teacher_cls = teacher_logits[:, coordinate_channels:]
        probability = teacher_cls.sigmoid()
        cross_entropy = F.binary_cross_entropy_with_logits(student_cls, probability, reduction="none")
        entropy = F.binary_cross_entropy_with_logits(teacher_cls, probability, reduction="none")
        class_terms.append(((cross_entropy - entropy).sum(dim=1) * weights).sum())

        student_box = student_logits[:, :coordinate_channels].reshape(-1, 4, bins).log_softmax(dim=-1)
        teacher_box = teacher_logits[:, :coordinate_channels].reshape(-1, 4, bins).log_softmax(dim=-1)
        box_kl = F.kl_div(student_box, teacher_box, log_target=True, reduction="none").sum(dim=-1).mean(dim=-1)
        box_terms.append((box_kl * weights).sum())
        weight_terms.append(weights.sum())
        counts.append(foreground.sum())
        locations += score.numel()

    scale = temperature ** 2 / torch.stack(weight_terms).sum().clamp_min(1e-6)
    class_loss = torch.stack(class_terms).sum() * scale
    box_loss = torch.stack(box_terms).sum() * scale
    return class_loss, box_loss, torch.stack(counts).sum().float() / locations


class ImageOnlyDataset(YOLODataset):
    def get_labels(self):
        # Empty records let the standard image transforms run without opening label files.
        return [
            dict(im_file=file, cls=np.empty((0, 1), dtype=np.float32),
                 bboxes=np.empty((0, 4), dtype=np.float32), segments=[], keypoints=None,
                 normalized=True, bbox_format="xywh")
            for file in self.im_files
        ]


class AlignmentStudent(LocalizationStudent):
    def loss(self, batch, preds=None):
        if not self.training:
            return DetectionModel.loss(self, batch, preds)

        if preds is None:
            preds = self.forward(batch["img"])
        class_loss, box_loss, fraction = alignment_loss(
            preds, batch[ALIGNMENT_TARGETS], self.model[-1].reg_max, self.kd_temperature,
        )
        loss = (class_loss + box_loss) * batch["img"].shape[0]
        return loss, torch.stack((class_loss.detach(), box_loss.detach(), fraction))


class AlignmentTrainer(LocalizationTrainer):
    student_class = AlignmentStudent
    extra_loss_name = None
    alignment_names = ("kd_cls_kl", "kd_box_kl", "kd_pos_frac")
    validation_names = ("box_loss", "cls_loss", "dfl_loss")

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode == "val":
            return super().build_dataset(img_path, mode, batch)
        return ImageOnlyDataset(
            img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True,
            hyp=self.args, rect=False, cache=self.args.cache or None, single_cls=False,
            stride=self.stride, pad=0.0, prefix="train: ", task="detect", data=self.data,
            fraction=self.args.fraction,
        )

    def get_validator(self):
        validator = super().get_validator()
        self.loss_names = self.alignment_names
        return validator

    def label_loss_items(self, loss_items=None, prefix="train"):
        names = self.validation_names if prefix == "val" else self.alignment_names
        keys = [f"{prefix}/{name}" for name in names]
        if loss_items is None:
            return keys
        return dict(zip(keys, (round(float(item), 5) for item in loss_items), strict=True))

    def preprocess_batch(self, batch):
        batch = DetectionTrainer.preprocess_batch(self, batch)
        with torch.no_grad():
            _, batch[ALIGNMENT_TARGETS] = self.teacher(batch["img"])
        return batch
