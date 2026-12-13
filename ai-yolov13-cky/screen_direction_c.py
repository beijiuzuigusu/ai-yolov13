"""Screen literature-backed detection distillation variants without restarting a winning run."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment import (
    HERE, LOCALIZATION_DEFAULTS, OFFICIAL_N_SHA256, TRAIN_DEFAULTS, coco_root, digest,
    evaluate_coco_checkpoint, git, gpu_ids, official_teacher, read_json, write_dataset_yaml, write_json,
)

import torch
from torch.nn import functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import de_parallel

from cwd_training import CWDStudent, CWDTrainer, capture_features, feature_channels, plain_student

LD = "https://openaccess.thecvf.com/content/CVPR2022/papers/Zheng_Localization_Distillation_for_Dense_Object_Detection_CVPR_2022_paper.pdf"
DIST = "https://proceedings.neurips.cc/paper_files/paper/2022/hash/da669dfd3c36c93905a17ddba01eef06-Abstract-Conference.html"
CWD = "https://openaccess.thecvf.com/content/ICCV2021/html/Shu_Channel-Wise_Knowledge_Distillation_for_Dense_Prediction_ICCV_2021_paper.html"
FREEZE = "https://arxiv.org/abs/2202.10054"
LWF = "https://arxiv.org/abs/1606.09282"
RANK = "https://arxiv.org/abs/2112.04840"
SCALE = "https://openaccess.thecvf.com/content/CVPR2023/html/Zhu_ScaleKD_Distilling_Scale-Aware_Knowledge_in_Small_Object_Detector_CVPR_2023_paper.html"
SCORE_FEATURES = "https://docs.ultralytics.com/guides/knowledge-distillation/#how-it-works"
LAD = "https://openaccess.thecvf.com/content/WACV2022/papers/Nguyen_Improving_Object_Detection_by_Label_Assignment_Distillation_WACV_2022_paper.pdf"
WISE_FT = "https://arxiv.org/abs/2109.01903"
CROSS_RES = "https://openaccess.thecvf.com/content/CVPR2021/papers/Qi_Multi-Scale_Aligned_Distillation_for_Low-Resolution_Detection_CVPR_2021_paper.pdf"
DEFEAT = "https://openaccess.thecvf.com/content/CVPR2021/papers/Guo_Distilling_Object_Detectors_via_Decoupled_Features_CVPR_2021_paper.pdf"
MULTI_TEACHER = "https://proceedings.mlr.press/v202/cao23c.html"

# The specific recipes below are adaptations, with the originating papers recorded per run.
RECIPES = {
    "ld_head": dict(mode="ld", freeze=32, lr=1e-4, weight=0.25, papers=[LD, FREEZE]),
    "quality_ld_head": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25, papers=[LD, FREEZE]),
    "dist_head": dict(mode="correlation", freeze=32, lr=1e-4, weight=0.25, papers=[DIST, FREEZE]),
    "quality_ld_neck": dict(mode="quality", freeze=9, lr=1e-4, weight=0.25, papers=[LD, FREEZE]),
    "cwd_p4_neck": dict(mode="cwd", freeze=9, lr=1e-4, weight=0.25, papers=[CWD, FREEZE]),
    "quality_ld_head_low_lr": dict(mode="quality", freeze=32, lr=2e-5, weight=0.25, papers=[LD, FREEZE]),
    "ld_head_mosaic": dict(mode="ld", freeze=32, lr=1e-4, weight=0.25, mosaic=True, papers=[
        LD, "https://github.com/iMoonLab/yolov13#3-training",
    ]),
}
FOLLOW_UPS = {
    "quality_ld_box_only_fixed_bn": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                         box_only=True, fixed_bn=True, papers=[LD, FREEZE]),
    "quality_ld_box_only": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                box_only=True, papers=[LD, FREEZE]),
    "quality_ld_fixed_bn": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                fixed_bn=True, papers=[LD, FREEZE]),
    "quality_ld_weight_average": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                      blend=0.5, papers=[LD, WISE_FT]),
    "reference_ld_head": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                              reference=True, papers=[LD, LWF]),
    "teacher_rank_head": dict(mode="ranking", freeze=32, lr=1e-4, weight=0.25, papers=[RANK, FREEZE]),
    "quality_ld_small": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                             small_weight=3.0, papers=[LD, SCALE]),
    "quality_ld_high_iou": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25, min_iou=0.75,
                                papers=[LD, "https://openaccess.thecvf.com/content/ICCV2021/html/Xu_End-to-End_Semi-Supervised_Object_Detection_With_Soft_Teacher_ICCV_2021_paper.html"]),
    "ld_head_temperature10": dict(mode="ld", freeze=32, lr=1e-4, weight=0.25, temperature=10,
                                  papers=[LD, FREEZE]),
    "ld_head_neighbors": dict(mode="ld", freeze=32, lr=1e-4, weight=0.25, neighbors=True,
                              papers=[LD, FREEZE]),
    "score_feature_neck": dict(mode="feature", freeze=9, lr=1e-4, weight=0.5,
                               papers=[SCORE_FEATURES, FREEZE]),
    "teacher_assigned_ld": dict(mode="ld", freeze=32, lr=1e-4, weight=0.25,
                                teacher_assignment=True, papers=[LD, LAD]),
}
EXTENSIONS = {
    "score_feature_teacher768": dict(mode="feature", freeze=9, lr=1e-4, weight=0.5,
                                     teacher_size=768, papers=[CROSS_RES, SCORE_FEATURES]),
    "quality_ld_with_ranking": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                    rank_weight=0.5, papers=[LD, RANK]),
    "quality_ld_with_background": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                       background_weight=0.5, papers=[LD, DEFEAT, RANK]),
    "quality_ld_box_only_stronger": dict(mode="quality", freeze=32, lr=1e-4, weight=1.0,
                                         box_only=True, fixed_bn=True, papers=[LD, FREEZE]),
    "quality_ld_p4p5_box_only": dict(mode="quality", freeze=32, lr=1e-4, weight=0.25,
                                     box_only=True, stage_min=1, papers=[LD, SCALE]),
    "quality_ld_teacher_box_only": dict(mode="quality", freeze=32, lr=1e-4, weight=1.0,
                                        box_only=True, fixed_bn=True, teacher_objective=True, papers=[
                                            LD, "https://arxiv.org/abs/2105.10633",
                                        ]),
    "quality_ld_flip_teacher": dict(mode="quality", freeze=32, lr=1e-4, weight=1.0, box_only=True,
                                    fixed_bn=True, flip_teacher=True, papers=[LD, MULTI_TEACHER]),
    "quality_ld_teacher768_outputs": dict(mode="quality", freeze=32, lr=1e-4, weight=1.0, box_only=True,
                                          fixed_bn=True, teacher_size=768, papers=[CROSS_RES, LD]),
}
ALL_RECIPES = {**RECIPES, **FOLLOW_UPS, **EXTENSIONS}
FINE_PYRAMID = {
    "cwd_p2": ["p2"],
    "cwd_p3": ["p3"],
    "cwd_p2p3": ["p2", "p3"],
}
MILESTONES = (1, 3, 5, 10)
TEACHER_RAW = "screen_teacher_raw"
REFERENCE_RAW = "screen_reference_raw"
TEACHER_FEATURES = "screen_teacher_features"
LEVELS = ("p3", "p4", "p5")


class ScreenStudent(DetectionModel):
    def loss(self, batch, preds=None):
        if not self.training:
            detection, items = super().loss(batch, preds)
            return detection, torch.cat((items, items.new_zeros(1)))

        if preds is None:
            preds = self.forward(batch["img"])
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        assignment = []

        def capture(_module, _inputs, outputs):
            labels, boxes, scores, foreground, instances = outputs
            foreground = foreground.bool()
            assignment.append((labels[foreground], boxes[foreground], scores[foreground], foreground,
                               instances[foreground]))

        handle = self.criterion.assigner.register_forward_hook(capture)
        try:
            detection, items = self.criterion(preds, batch)
        finally:
            handle.remove()

        labels, boxes, scores, foreground, instances = assignment[0]
        if self.screen_recipe.get("teacher_assignment"):
            labels, boxes, scores, foreground, instances = self.assign_with_teacher(batch)
        if stage_min := self.screen_recipe.get("stage_min"):
            offset = sum(level.shape[-2] * level.shape[-1] for level in preds[:stage_min])
            keep = foreground.nonzero()[:, 1] >= offset
            foreground = foreground.clone()
            foreground[:, :offset] = False
            labels, boxes, scores, instances = labels[keep], boxes[keep], scores[keep], instances[keep]
        teacher_levels = batch[TEACHER_RAW]
        bins = self.model[-1].reg_max
        if teacher_size := self.screen_recipe.get("teacher_size"):
            teacher_levels = [
                F.interpolate(t, size=s.shape[-2:], mode="bilinear", align_corners=False)
                for s, t in zip(preds, teacher_levels, strict=True)
            ]
        student, teacher = (
            torch.cat([scale.flatten(2) for scale in levels], dim=2).transpose(1, 2)[foreground].float()
            for levels in (preds, teacher_levels)
        )
        if teacher_size:
            scale = batch["img"].shape[-1] / teacher_size
            teacher_box = rescale_box_bins(teacher[:, :4 * bins].reshape(-1, 4, bins), scale)
            teacher = torch.cat((teacher_box.flatten(1), teacher[:, 4 * bins:]), dim=1)
        distill = self.distill(student, teacher, bins, labels, boxes, scores, foreground, instances, preds)
        if rank_weight := self.screen_recipe.get("rank_weight"):
            distill = distill + rank_weight * self.rank_loss(student, teacher, bins, labels, foreground, instances)
        if background_weight := self.screen_recipe.get("background_weight"):
            distill = distill + background_weight * background_loss(preds, batch[TEACHER_RAW], bins, foreground)
        kd = self.screen_recipe["weight"] * distill
        if self.screen_recipe.get("neighbors"):
            kd = kd + 0.25 * self.screen_recipe["weight"] * neighbor_loss(
                preds, batch[TEACHER_RAW], bins, foreground,
            )
        if self.screen_recipe.get("reference"):
            # Preserve the classification response of the trained N while learning S box distributions.
            anchor_loss = 0.0
            for s_level, n_level in zip(preds, batch[REFERENCE_RAW], strict=True):
                s_cls = s_level[:, 4 * bins:].float()
                n_cls = n_level[:, 4 * bins:].float()
                weights = n_cls.detach().sigmoid().amax(dim=1).clamp_min(0.01)
                target = n_cls.sigmoid()
                cross_entropy = F.binary_cross_entropy_with_logits(s_cls, target, reduction="none")
                entropy = F.binary_cross_entropy_with_logits(n_cls, target, reduction="none")
                anchor_loss = anchor_loss + ((cross_entropy - entropy).sum(dim=1) * weights).sum() / weights.sum()
            kd = kd + 0.25 * anchor_loss / len(preds)
        supervised = 0.0 if self.screen_recipe.get("teacher_objective") else detection
        return supervised + kd * batch["img"].shape[0], torch.cat((items, kd.detach().view(1)))

    @torch.no_grad()
    def assign_with_teacher(self, batch):
        levels = batch[TEACHER_RAW]
        batch_size = batch["img"].shape[0]
        bins = self.model[-1].reg_max
        logits = torch.cat([level.flatten(2) for level in levels], dim=2).transpose(1, 2).contiguous()
        anchor_points, strides = make_anchors(levels, self.stride, 0.5)
        h, w = batch["img"].shape[-2:]
        raw_targets = torch.cat((batch["batch_idx"].reshape(-1, 1), batch["cls"].reshape(-1, 1), batch["bboxes"]), 1)
        targets = self.criterion.preprocess(
            raw_targets.to(logits.device), batch_size, logits.new_tensor([w, h, w, h]),
        )
        gt_labels, gt_boxes = targets.split((1, 4), dim=-1)
        locations = self.criterion.bbox_decode(anchor_points, logits[..., :4 * bins].contiguous())
        labels, boxes, scores, foreground, instances = self.criterion.assigner(
            logits[..., 4 * bins:].sigmoid(), (locations * strides).to(gt_boxes.dtype),
            anchor_points * strides, gt_labels, gt_boxes, gt_boxes.sum(-1, keepdim=True) > 0,
        )
        foreground = foreground.bool()
        return labels[foreground], boxes[foreground], scores[foreground], foreground, instances[foreground]

    def distill(self, student, teacher, bins, labels, boxes, scores, foreground, instances, preds):
        mode = self.screen_recipe["mode"]
        if mode == "ranking":
            return self.rank_loss(student, teacher, bins, labels, foreground, instances)
        if mode == "correlation":
            student_prob = (student[:, 4 * bins:] / 2).sigmoid()
            teacher_prob = (teacher[:, 4 * bins:] / 2).sigmoid()
            a = student_prob - student_prob.mean(dim=-1, keepdim=True)
            b = teacher_prob - teacher_prob.mean(dim=-1, keepdim=True)
            discrepancy = 1 - F.cosine_similarity(a, b, dim=-1, eps=1e-6)
            weights = scores.amax(dim=-1).float()
        else:
            s_box = student[:, :4 * bins].reshape(-1, 4, bins)
            t_box = teacher[:, :4 * bins].reshape(-1, 4, bins)
            temperature = self.screen_recipe.get("temperature", 2)
            discrepancy = box_distribution_kl(s_box, t_box, temperature)
            weights = scores.amax(dim=-1).float()
            if mode == "quality":
                with torch.no_grad():
                    anchors, strides = make_anchors(preds, self.stride, 0.5)
                    anchors = anchors.expand(foreground.shape[0], -1, -1)[foreground].float()
                    strides = strides.expand(foreground.shape[0], -1, -1)[foreground].float()
                    support = torch.arange(bins, device=student.device, dtype=torch.float32)

                    def decode(logits):
                        distances = logits.softmax(dim=-1).matmul(support)
                        return torch.cat((anchors - distances[:, :2], anchors + distances[:, 2:]), dim=-1) * strides

                    t_iou = bbox_iou(decode(t_box), boxes.float(), xywh=False).flatten()
                    s_iou = bbox_iou(decode(s_box), boxes.float(), xywh=False).flatten()
                    t_prob = teacher[:, 4 * bins:].gather(1, labels.long().reshape(-1, 1)).flatten().sigmoid()
                    min_iou = self.screen_recipe.get("min_iou", 0.5)
                    weights = weights * (t_iou > s_iou) * (t_iou >= min_iou) * t_prob
            if small_weight := self.screen_recipe.get("small_weight"):
                area = (boxes[:, 2:] - boxes[:, :2]).prod(dim=-1)
                weights = weights * torch.where(area < 32 ** 2, small_weight, 1.0)
        return (discrepancy * weights).sum() / weights.sum().clamp_min(1e-6)

    def rank_loss(self, student, teacher, bins, labels, foreground, instances):
        # Compare teacher-preferred pairs within each ground-truth instance.
        cls_index = labels.long().reshape(-1, 1)
        s_cls = student[:, 4 * bins:].gather(1, cls_index).flatten()
        t_cls = teacher[:, 4 * bins:].gather(1, cls_index).flatten()
        image = foreground.nonzero()[:, 0]
        group = image * self.criterion.assigner.n_max_boxes + instances.long()
        order = torch.argsort(group, stable=True)
        group, s_cls, t_cls = group[order], s_cls[order], t_cls[order]
        t_gap = (t_cls[1:] - t_cls[:-1]).detach()
        s_gap = s_cls[1:] - s_cls[:-1]
        valid = (group[1:] == group[:-1]) & (t_gap.abs() >= 0.25)
        pair_loss = F.softplus(-s_gap * t_gap.sign())
        return (pair_loss * valid).sum() / valid.sum().clamp_min(1)


def box_distribution_kl(student, teacher, temperature):
    s_log = (student / temperature).log_softmax(dim=-1)
    t_log = (teacher / temperature).log_softmax(dim=-1)
    return F.kl_div(s_log, t_log, log_target=True, reduction="none").sum(-1).mean(-1) * temperature ** 2


def rescale_box_bins(logits, scale):
    bins = logits.shape[-1]
    distances = (torch.arange(bins, device=logits.device, dtype=logits.dtype) * scale).clamp_max(bins - 1)
    lower, upper = distances.floor().long(), distances.ceil().long()
    remainder = distances - lower
    probabilities = logits.softmax(dim=-1)
    remapped = torch.zeros_like(probabilities)
    remapped.scatter_add_(-1, lower.expand_as(remapped), probabilities * (1 - remainder))
    remapped.scatter_add_(-1, upper.expand_as(remapped), probabilities * remainder)
    return remapped.clamp_min(1e-8).log()


def neighbor_loss(student, teacher, bins, foreground):
    level_sizes = [level.shape[-2] * level.shape[-1] for level in student]
    terms, weights = [], []
    for s_level, t_level, selected in zip(student, teacher, foreground.split(level_sizes, dim=1), strict=True):
        shape = (s_level.shape[0], *s_level.shape[-2:])
        selected = selected.reshape(shape)
        nearby = F.max_pool2d(selected[:, None].float(), 3, stride=1, padding=1)[:, 0].bool() & ~selected
        confidence = t_level[:, 4 * bins:].amax(dim=1).float().sigmoid()
        nearby &= confidence >= 0.1
        s_box = s_level[:, :4 * bins].permute(0, 2, 3, 1)[nearby].float().reshape(-1, 4, bins)
        t_box = t_level[:, :4 * bins].permute(0, 2, 3, 1)[nearby].float().reshape(-1, 4, bins)
        weight = confidence[nearby].square()
        terms.append((box_distribution_kl(s_box, t_box, 2) * weight).sum())
        weights.append(weight.sum())
    return torch.stack(terms).sum() / torch.stack(weights).sum().clamp_min(1e-6)


def background_loss(student, teacher, bins, foreground):
    level_sizes = [level.shape[-2] * level.shape[-1] for level in student]
    terms, counts = [], []
    for s_level, t_level, selected in zip(student, teacher, foreground.split(level_sizes, dim=1), strict=True):
        selected = selected.reshape(s_level.shape[0], 1, *s_level.shape[-2:])
        near_object = F.max_pool2d(selected.float(), 3, stride=1, padding=1)[:, 0].bool()
        s_logits, s_class = s_level[:, 4 * bins:].max(dim=1)
        t_classes = t_level[:, 4 * bins:]
        t_logits = t_classes.gather(1, s_class[:, None])[:, 0].float()
        eligible = (~near_object & (s_logits.detach().float().sigmoid() >= 0.15)
                    & (t_classes.amax(dim=1).float().sigmoid() < 0.10))
        s_logits, t_logits = s_logits[eligible].float(), t_logits[eligible]
        probability = t_logits.sigmoid()
        terms.append(F.binary_cross_entropy_with_logits(s_logits, probability, reduction="sum")
                     - F.binary_cross_entropy_with_logits(t_logits, probability, reduction="sum"))
        counts.append(eligible.sum())
    return torch.stack(terms).sum() / torch.stack(counts).sum().clamp_min(1)


def restore_horizontal_flip(raw, bins):
    left, top, right, bottom, classes = raw.split((bins, bins, bins, bins, raw.shape[1] - 4 * bins), dim=1)
    return torch.cat((right, top, left, bottom, classes), dim=1).flip(-1)


class ScoreFeatureStudent(CWDStudent):
    def loss(self, batch, preds=None):
        if not self.training:
            return super().loss(batch, preds)
        levels = batch[TEACHER_FEATURES]
        with capture_features(self, LEVELS) as features:
            detection, items = DetectionModel.loss(self, batch)
        terms = []
        for level, logits in zip(LEVELS, batch[TEACHER_RAW], strict=True):
            student = self.cwd_projectors[level](features[level]).float()
            weight = logits[:, 4 * self.model[-1].reg_max:].amax(dim=1, keepdim=True).float().sigmoid().square()
            target = levels[level].float()
            if target.shape[-2:] != student.shape[-2:]:
                size = student.shape[-2:]
                target = F.interpolate(target, size=size, mode="bilinear", align_corners=False)
                weight = F.interpolate(weight, size=size, mode="bilinear", align_corners=False)
            weight = weight[:, 0]
            error = (student - target).square().mean(dim=1)
            terms.append((error * weight).sum() / weight.sum().clamp_min(1e-6))
        kd = self.cwd_weight * torch.stack(terms).mean()
        return detection + kd * batch["img"].shape[0], torch.cat((items, kd.detach().view(1)))


class ScreenTrainer(CWDTrainer):
    def __init__(self, *, recipe, **kwargs):
        self.recipe = recipe
        self.reference = None
        super().__init__(**kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.recipe["mode"] in {"cwd", "control"}:
            return super().get_model(cfg, weights, verbose)
        self.load_teacher(self.cwd_options["teacher"])
        if self.recipe["mode"] == "feature":
            student = ScoreFeatureStudent(cfg, self.data["nc"], LEVELS, feature_channels(self.teacher, LEVELS),
                                          2, self.recipe["weight"], verbose)
            student.model.load_state_dict(weights.model.state_dict(), strict=True)
            return student
        if self.recipe.get("reference"):
            from ultralytics.nn.tasks import attempt_load_one_weight

            self.reference, _ = attempt_load_one_weight(HERE / "weights/yolov13n.pt", device=self.device)
            self.reference.requires_grad_(False).eval()
        student = ScreenStudent(cfg, nc=self.data["nc"], verbose=verbose)
        student.load_state_dict(weights.state_dict(), strict=True)
        student.screen_recipe = self.recipe
        return student

    @property
    def extra_loss_name(self):
        return None if self.recipe["mode"] == "control" else "screen_kd"

    def preprocess_batch(self, batch):
        if self.recipe["mode"] in {"cwd", "control"}:
            return super().preprocess_batch(batch)
        batch = DetectionTrainer.preprocess_batch(self, batch)
        with torch.no_grad():
            images = batch["img"]
            if size := self.recipe.get("teacher_size"):
                images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
            if self.recipe["mode"] == "feature":
                with capture_features(self.teacher, LEVELS) as features:
                    _, batch[TEACHER_RAW] = self.teacher(images)
                batch[TEACHER_FEATURES] = features
            else:
                _, batch[TEACHER_RAW] = self.teacher(images)
                if self.recipe.get("flip_teacher"):
                    _, flipped = self.teacher(batch["img"].flip(-1))
                    bins = self.teacher.model[-1].reg_max
                    batch[TEACHER_RAW] = [
                        (plain + restore_horizontal_flip(view, bins)) * 0.5
                        for plain, view in zip(batch[TEACHER_RAW], flipped, strict=True)
                    ]
            if self.reference is not None:
                _, batch[REFERENCE_RAW] = self.reference(batch["img"])
        return batch

    def optimizer_step(self):
        if self.recipe.get("box_only"):
            class_branch = de_parallel(self.model).model[-1].cv3
            for parameter in class_branch.parameters():
                parameter.grad = None
        super().optimizer_step()


def freeze_stats(state):
    if getattr(state, "_frozen_epoch", None) != state.epoch:
        model = de_parallel(state.model)
        for layer in model.model[:state.recipe["freeze"]]:
            layer.eval()
        if state.recipe.get("box_only"):
            model.model[-1].cv3.eval()
        if state.recipe.get("fixed_bn"):
            for layer in model.model[-1].modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
        state._frozen_epoch = state.epoch


def blend_with_official(student, ratio):
    from ultralytics.nn.tasks import attempt_load_one_weight

    original, _ = attempt_load_one_weight(HERE / "weights/yolov13n.pt", device="cpu")
    reference = original.fuse(verbose=False).state_dict()
    student.float().fuse(verbose=False)
    student.load_state_dict({
        key: reference[key].lerp(value, ratio) if value.is_floating_point() else value
        for key, value in student.state_dict().items()
    }, strict=True)
    return student


def has_stable_gain(trend):
    measures = trend["epochs"]
    return all(str(epoch) in measures and measures[str(epoch)]["delta_ap"] > 0 for epoch in MILESTONES) and (
        measures["10"]["AP"] >= measures["1"]["AP"]
    )


def has_final_gain(trend):
    measures = trend["epochs"]
    return ("10" in measures and measures["1"]["delta_ap"] > 0 and measures["10"]["delta_ap"] > 0
            and measures["10"]["AP"] >= measures["1"]["AP"])


def epoch_callback(state, config, run):
    step = state.epoch + 1
    if step not in config.get("evaluation_steps", MILESTONES):
        return
    offset = config.get("epoch_offset", 0)
    epoch = offset + step
    with torch.random.fork_rng(devices=[]):
        weight = run / "weights" / f"screen-epoch{epoch:02d}.pt"
        temporary = weight.with_suffix(".tmp")
        student = plain_student(state.ema.ema)
        if ratio := config["recipe"].get("blend"):
            student = blend_with_official(student, ratio)
        torch.save({"model": student}, temporary)
        temporary.replace(weight)
        result = evaluate_coco_checkpoint(
            run / "coco_eval" / f"epoch{epoch:02d}", run / "coco.yaml", Path(config["coco"]),
            weight, 640, config["commit"], "screen EMA",
        )
    trend_file = run / "screen.json"
    trend = read_json(trend_file) if trend_file.exists() else {"baseline": config["baseline"], "epochs": {}}
    trend["epochs"][str(epoch)] = {**result, "delta_ap": result["AP"] - config["baseline"]}
    # The trainer broadcasts stop to all ranks after on_model_save.
    if offset:
        trend["decision"] = "extension_complete" if step == state.epochs else "extension_running"
    elif config["recipe"].get("fixed_schedule"):
        trend["decision"] = "completed_10" if step == state.epochs else "continue_to_10"
    elif epoch == 1:
        if config.get("diagnostic"):
            state.stop = True
            trend["decision"] = "one_epoch_control"
        else:
            state.stop = not config.get("force_ten") and result["AP"] <= config["baseline"]
            trend["decision"] = "reject_at_1" if state.stop else "continue_to_10"
    elif epoch == 10:
        trend["decision"] = "positive_at_all_milestones" if has_stable_gain(trend) else "not_stable"
    write_json(trend_file, trend)
    print(f"SCREEN {run.name} epoch={epoch} AP={100*result['AP']:.4f} "
          f"delta={100*(result['AP']-config['baseline']):+.4f} {trend['decision']}", flush=True)


def fit(path):
    config = read_json(path / "config.json")
    recipe = config["recipe"]
    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    levels = recipe.get("levels", ["p4"]) if recipe["mode"] == "cwd" else []
    trainer = ScreenTrainer(
        recipe=recipe, overrides=config["options"],
        cwd_options=dict(teacher=config["teacher"], levels=levels,
                         temperature=2, weight=recipe["weight"]),
    )
    trainer.add_callback("on_train_batch_start", freeze_stats)
    if int(os.environ.get("RANK", "-1")) in (-1, 0):
        trainer.add_callback("on_model_save", lambda state: epoch_callback(state, config, path))
    trainer.train()


def run_one(project, name, recipe, device, common_config, seed=0, force_ten=False, diagnostic=False):
    run = project / name
    if (run / "done.json").exists():
        return read_json(run / "done.json")
    if run.exists():
        archived = run.with_name(f".{name}-incomplete-{time.time_ns()}")
        run.rename(archived)
        print(f"Archived interrupted run in {archived}", flush=True)
    run.mkdir()
    root = Path(common_config["coco"])
    write_dataset_yaml(run / "coco.yaml", root)
    options = dict(
        **{**TRAIN_DEFAULTS, **LOCALIZATION_DEFAULTS},
        data=str(run / "coco.yaml"), project=str(project), name=name, device=device,
        epochs=10, imgsz=640, batch=256, seed=seed, workers=8, freeze=recipe["freeze"],
    )
    options.update(pretrained=common_config["official_student"], lr0=recipe["lr"], plots=False, warmup_bias_lr=0.0)
    if recipe.get("mosaic"):
        options.update(scale=0.5, mosaic=1.0, copy_paste=0.1, close_mosaic=2)
    config = dict(common_config, recipe=recipe, options=options, force_ten=force_ten, diagnostic=diagnostic,
                  screen_sha256=digest(Path(__file__)))
    return launch_run(run, config)


def launch_run(run, config):
    write_json(run / "config.json", config)
    device = config["options"]["device"]
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node",
               str(len(device.split(","))), __file__, "--fit", str(run)]
    print(f"START {run.name}: {config['recipe']}", flush=True)
    with (run / "train.log").open("w") as stream:
        status = subprocess.run(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        print(f"FAILED {run.name}: see {run / 'train.log'}", flush=True)
        return None
    trend = read_json(run / "screen.json")
    write_json(run / "done.json", trend)
    print(f"FINISH {run.name}: {trend['decision']}", flush=True)
    return trend


def extend(args):
    source = args.extend.resolve(strict=True)
    config = read_json(source / "config.json")
    trend = read_json(source / "done.json")
    previous_epochs = config["options"]["epochs"]
    start_epoch = config.get("epoch_offset", 0) + previous_epochs
    checkpoint_name = f"epoch{start_epoch:02d}"
    weights = source / "weights" / f"screen-{checkpoint_name}.pt"
    metrics = read_json(source / "coco_eval" / checkpoint_name / "metrics.json")
    weight_hash = digest(weights)
    if (metrics["weight_sha256"] != weight_hash or str(start_epoch) not in trend["epochs"]
            or trend["epochs"][str(start_epoch)]["AP"] != metrics["AP"]):
        raise ValueError(f"Could not verify the evaluated checkpoint at epoch {start_epoch}.")
    with (source / "results.csv").open() as stream:
        last = list(csv.DictReader(stream))[-1]
    last = {key.strip(): value for key, value in last.items()}
    if int(last["epoch"]) != previous_epochs:
        raise ValueError("The source result log does not match its completed schedule.")
    start_lr = args.extension_lr if args.extension_lr is not None else float(last["lr/pg0"])
    project = args.project.resolve()
    extra_epochs = args.extra_epochs
    run = project / f"{source.name}-e{start_epoch + extra_epochs}"
    options = dict(config["options"], data=str(run / "coco.yaml"), project=str(project), name=run.name,
                   device=args.device, pretrained=str(weights), epochs=extra_epochs, lr0=start_lr, warmup_epochs=0.0)
    evaluation_steps = sorted(
        {step for step in (*MILESTONES, 15, *range(20, extra_epochs + 1, 10)) if step <= extra_epochs}
        | {extra_epochs}
    )
    config.update(
        options=options, baseline=metrics["AP"], official_baseline=config.get("official_baseline", trend["baseline"]),
        epoch_offset=start_epoch, source_checkpoint=str(weights), student_sha256=weight_hash,
        screen_sha256=digest(Path(__file__)),
        force_ten=True, diagnostic=False, evaluation_steps=evaluation_steps,
    )
    if (run / "done.json").is_file():
        saved = read_json(run / "config.json")
        if any(config[key] != saved[key] for key in ("options", "source_checkpoint", "student_sha256", "recipe")):
            raise ValueError(f"The completed continuation has a different configuration: {run}")
        print(f"SKIP {run.name}: already completed", flush=True)
        return
    run.mkdir(parents=True, exist_ok=False)
    write_dataset_yaml(run / "coco.yaml", Path(config["coco"]))
    if launch_run(run, config) is None:
        raise SystemExit(1)


def confirm(project, name, recipe, device, config):
    first = read_json(project / name / "done.json")
    repeated = run_one(project, f"{name}-seed1", recipe, device, config, seed=1)
    if not repeated or not has_final_gain(repeated):
        write_json(project / name / "confirmation.json", dict(
            stable=False, comparisons=[], repeated=repeated,
        ))
        return False
    comparisons = []
    control = {**recipe, "mode": "control", "weight": 0, "reference": False}
    for seed, distilled in enumerate((first, repeated)):
        supervised = run_one(project, f"{name}-supervised-seed{seed}", control, device, config,
                             seed=seed, force_ten=True)
        if not supervised:
            return False
        student_ap = distilled["epochs"]["10"]["AP"]
        control_ap = supervised["epochs"]["10"]["AP"]
        comparisons.append(dict(seed=seed, distilled_AP=student_ap, supervised_AP=control_ap,
                                delta_AP=student_ap - control_ap))
    stable = all(item["delta_AP"] > 0 for item in comparisons)
    write_json(project / name / "confirmation.json", dict(
        stable=stable, comparisons=comparisons,
        all_milestones_above_initial=all(has_stable_gain(result) for result in (first, repeated)),
    ))
    return stable


def official_screen_config(args):
    baseline_file = HERE / "report-direction-c/metrics/metrics_official_n.json"
    baseline = read_json(baseline_file)
    root = coco_root(args.coco)
    student = (args.weights_dir / "yolov13n.pt").expanduser().resolve(strict=True)
    teacher = official_teacher(args.weights_dir / "yolov13s.pt")
    student_hash = digest(student)
    if student_hash != OFFICIAL_N_SHA256:
        raise ValueError("Expected the official YOLOv13-N initialization.")
    if baseline["annotation_sha256"] != digest(root / "annotations/instances_val2017.json"):
        raise ValueError("The reference used different COCO annotations.")
    return dict(commit=git("rev-parse", "HEAD"), coco=str(root), teacher=teacher, official_student=str(student),
                baseline=baseline["AP"], student_sha256=student_hash)


def paired_start(args):
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    config = official_screen_config(args)
    recipe = ALL_RECIPES["quality_ld_flip_teacher"]
    control = {**recipe, "mode": "control", "weight": 0, "reference": False}
    for seed in (0, 1):
        distilled_name = "quality_ld_flip_teacher" if seed == 0 else "quality_ld_flip_teacher-seed1"
        control_name = f"quality_ld_flip_teacher-supervised-seed{seed}"
        for name, variant in ((distilled_name, recipe), (control_name, control)):
            trend = run_one(project, name, variant, args.device, config, seed=seed, force_ten=True)
            if trend is None or "10" not in trend["epochs"]:
                raise SystemExit(f"The 10-epoch stage did not complete: {name}")


def fine_pyramid(args):
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    config = official_screen_config(args)
    failed = []
    for name, levels in FINE_PYRAMID.items():
        recipe = dict(mode="cwd", levels=levels, freeze=2, lr=1e-4, weight=0.25 / len(levels),
                      fixed_schedule=True, papers=[CWD])
        if run_one(project, name, recipe, args.device, config, force_ten=True) is None:
            failed.append(name)
    temporary = project / "summary.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("run", "epoch", "AP", "AP50", "AP75", "APs", "APm", "APl", "AP_change_vs_official_N"))
        for name in FINE_PYRAMID:
            report = project / name / "screen.json"
            if not report.is_file():
                continue
            for epoch, metrics in read_json(report)["epochs"].items():
                keys = ("AP", "AP50", "AP75", "APs", "APm", "APl", "delta_ap")
                writer.writerow((name, epoch, *(f"{100 * metrics[key]:.4f}" for key in keys)))
    temporary.replace(project / "summary.csv")
    if failed:
        raise SystemExit(f"Runs that failed: {', '.join(failed)}")


def queue(args):
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    config = official_screen_config(args)
    repeat_after_screening = []
    for name in args.methods:
        if name == "quality_ld_weight_average" and (
            probe := project / "quality_ld_weight_average_probe/coco_eval/metrics.json"
        ).is_file() and read_json(probe)["AP"] <= config["baseline"]:
            print("SKIP quality_ld_weight_average: its one-epoch weight-average probe was below baseline.", flush=True)
            continue
        recipe = ALL_RECIPES[name]
        trend = run_one(project, name, recipe, args.device, config)
        if trend and has_stable_gain(trend):
            if not args.confirm or confirm(project, name, recipe, args.device, config):
                if args.confirm:
                    write_json(project / "search_result.json", {"stable": True, "method": name})
                return
        elif args.confirm and trend and has_final_gain(trend):
            repeat_after_screening.append(name)
    if args.confirm:
        for name in repeat_after_screening:
            if confirm(project, name, ALL_RECIPES[name], args.device, config):
                write_json(project / "search_result.json", {"stable": True, "method": name})
                return
        controls = {}
        for name in ("quality_ld_head", "quality_ld_box_only", "quality_ld_box_only_stronger"):
            recipe = {**ALL_RECIPES[name], "mode": "control", "weight": 0.0}
            trend = run_one(project, f"{name}-one-epoch-supervised", recipe, args.device, config,
                            diagnostic=True)
            if trend:
                controls[name] = trend["epochs"]["1"]["AP"]
        write_json(project / "search_result.json", {"stable": False, "tested_methods": args.methods,
                                                   "control_AP": controls})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--fit", type=Path)
    action.add_argument("--extend", type=Path, help="continue from the final evaluated checkpoint of a completed run")
    action.add_argument("--fine-pyramid", action="store_true", help="run P2, P3 and P2+P3 CWD for ten epochs each")
    action.add_argument("--paired-start", action="store_true", help="run both dual-view comparison arms for ten epochs")
    parser.add_argument("--device", type=gpu_ids, default="0,2,3,4")
    parser.add_argument("--coco", type=Path, default=HERE / "datasets/coco")
    parser.add_argument("--weights-dir", type=Path, default=HERE / "weights")
    parser.add_argument("--project", type=Path, default=HERE / "runs/coco640-direction-c-screen")
    parser.add_argument("--extra-epochs", type=int, default=10, help="number of epochs to add with --extend")
    parser.add_argument("--extension-lr", type=float, help="override the previous final learning rate with --extend")
    parser.add_argument("--methods", choices=ALL_RECIPES, nargs="+", default=list(ALL_RECIPES))
    parser.add_argument("--confirm", action="store_true", help="repeat qualifying runs and compare matched controls")
    args = parser.parse_args()
    if args.extra_epochs < 1:
        parser.error("--extra-epochs must be positive")
    if args.extension_lr is not None and (not math.isfinite(args.extension_lr) or args.extension_lr <= 0):
        parser.error("--extension-lr must be positive and finite")
    if args.fit:
        fit(args.fit)
    elif args.extend:
        extend(args)
    elif args.fine_pyramid:
        fine_pyramid(args)
    elif args.paired_start:
        paired_start(args)
    else:
        queue(args)
