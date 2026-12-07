"""Module 4: Low-Resource Prototype Alignment (LRPA).

Implements, from SAFRAN_Research_Approach.docx Section 10:
    mu_s = mean_{(I_i,y_i) in D_s} h_i                       script prototype
    q_s  = softmax_s( sim(h_i, mu_s) / tau )                 alignment probability
    L_proto = -sum_s y_s log(q_s)                            prototype alignment loss

mu_s is implemented as an EMA buffer (not a trained parameter) updated from
per-batch script means, which is the standard streaming estimator of the
doc's dataset-mean definition and is what makes prototype learning tractable
with minibatch SGD (as in prototypical networks / memory-bank approaches).
Gradients from L_proto flow into the encoder through h_i; the prototype
update itself is detached so the "target" doesn't chase the query.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LRPA(nn.Module):
    def __init__(self, d_model: int, num_scripts: int, momentum: float = 0.9, tau: float = 0.1):
        super().__init__()
        self.num_scripts = num_scripts
        self.momentum = momentum
        self.tau = tau
        self.register_buffer("prototypes", torch.zeros(num_scripts, d_model))
        self.register_buffer("initialized", torch.zeros(num_scripts, dtype=torch.bool))

    @torch.no_grad()
    def _update_prototypes(self, h: torch.Tensor, script_labels: torch.Tensor):
        for s in script_labels.unique():
            mask = script_labels == s
            batch_mean = h[mask].mean(dim=0)
            s = int(s.item())
            if not self.initialized[s]:
                self.prototypes[s] = batch_mean
                self.initialized[s] = True
            else:
                self.prototypes[s] = self.momentum * self.prototypes[s] + (1 - self.momentum) * batch_mean

    def forward(self, h: torch.Tensor, script_labels: torch.Tensor) -> dict:
        """h: [B, d] pooled candidate-region features. script_labels: [B] long in [0, num_scripts)."""
        if self.training:
            self._update_prototypes(h, script_labels)

        h_norm = F.normalize(h, dim=-1)
        proto_norm = F.normalize(self.prototypes, dim=-1)
        sim = h_norm @ proto_norm.t()  # [B, S]
        logits = sim / self.tau
        loss = F.cross_entropy(logits, script_labels)
        q = torch.softmax(logits, dim=-1)
        return {"q": q, "loss": loss, "logits": logits}

    def target_prototype(self, script_id: int) -> torch.Tensor:
        return self.prototypes[script_id]
