"""Evaluation metrics (SAFRAN_Research_Approach.docx Section 17):
    Precision, Recall, F1, IoU for detection; CER/WER helpers if a recognition
    head is ever attached on top of SAFRAN's detections.
"""
from dataclasses import dataclass, field
from typing import List

import torch

from safran.utils.boxes import pairwise_box_iou


@dataclass
class DetectionAccumulator:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    matched_ious: List[float] = field(default_factory=list)

    def update(self, pred_boxes: torch.Tensor, pred_scores: torch.Tensor, gt_boxes: torch.Tensor,
               iou_threshold: float = 0.5, score_threshold: float = 0.5):
        keep = pred_scores >= score_threshold
        pred_boxes = pred_boxes[keep]
        pred_scores = pred_scores[keep]

        if gt_boxes.numel() == 0:
            self.fp += pred_boxes.shape[0]
            return
        if pred_boxes.numel() == 0:
            self.fn += gt_boxes.shape[0]
            return

        order = torch.argsort(pred_scores, descending=True)
        pred_boxes = pred_boxes[order]
        iou = pairwise_box_iou(pred_boxes, gt_boxes)  # [P, G]

        gt_used = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
        for i in range(pred_boxes.shape[0]):
            row = iou[i].clone()
            row[gt_used] = -1
            best_j = int(torch.argmax(row).item())
            best_iou = row[best_j].item()
            if best_iou >= iou_threshold:
                self.tp += 1
                gt_used[best_j] = True
                self.matched_ious.append(best_iou)
            else:
                self.fp += 1
        self.fn += int((~gt_used).sum().item())

    def compute(self) -> dict:
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        mean_iou = sum(self.matched_ious) / len(self.matched_ious) if self.matched_ious else 0.0
        return {"precision": precision, "recall": recall, "f1": f1, "mean_iou": mean_iou,
                "tp": self.tp, "fp": self.fp, "fn": self.fn}


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def character_error_rate(pred: str, target: str) -> float:
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return _levenshtein(pred, target) / len(target)


def word_error_rate(pred: str, target: str) -> float:
    pred_words, target_words = pred.split(), target.split()
    if len(target_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    if len(pred_words) < len(target_words):
        pred_words, target_words = target_words, pred_words
    prev = list(range(len(target_words) + 1))
    for i, pw in enumerate(pred_words, 1):
        curr = [i] + [0] * len(target_words)
        for j, tw in enumerate(target_words, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (pw != tw))
        prev = curr
    return prev[-1] / len(target_words)
