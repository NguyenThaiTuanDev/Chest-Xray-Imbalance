import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):

        return self.loss_fn(
            logits.float(),
            targets.float()
        )


class WBCELoss(nn.Module):

    def __init__(self, pos_weights):

        super().__init__()

        self.register_buffer(
            "pos_weights",
            torch.as_tensor(
                pos_weights,
                dtype=torch.float32
            )
        )

    def forward(self, logits, targets):

        return F.binary_cross_entropy_with_logits(
            logits.float(),
            targets.float(),
            pos_weight=self.pos_weights
        )


class FocalLossMultiLabel(nn.Module):

    def __init__(self, gamma=2.0, alpha=0.25):

        super().__init__()

        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):

        logits = logits.float()
        targets = targets.float()

        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        pt = torch.exp(-bce_loss)

        focal_loss = (
            (1.0 - pt).pow(self.gamma)
            * bce_loss
        )

        if self.alpha is not None:

            alpha_t = (
                self.alpha * targets
                + (1.0 - self.alpha) * (1.0 - targets)
            )

            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


class AsymmetricLoss(nn.Module):

    def __init__(
        self,
        gamma_pos=0.0,
        gamma_neg=4.0,
        margin=0.05,
        eps=1e-8
    ):

        super().__init__()

        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.margin = margin
        self.eps = eps

    def forward(self, logits, targets):

        logits = logits.float()
        targets = targets.float()

        if (
            self.gamma_pos == 0.0
            and self.gamma_neg == 0.0
            and self.margin == 0.0
        ):

            return F.binary_cross_entropy_with_logits(
                logits,
                targets
            )

        probs_pos = torch.sigmoid(logits)

        probs_neg = 1.0 - probs_pos

        if self.margin > 0:

            probs_neg = (
                probs_neg + self.margin
            ).clamp(max=1.0)

        probs_pos = probs_pos.clamp(
            min=self.eps,
            max=1.0 - self.eps
        )

        probs_neg = probs_neg.clamp(
            min=self.eps,
            max=1.0 - self.eps
        )

        loss_pos = targets * torch.log(probs_pos)

        loss_neg = (
            (1.0 - targets)
            * torch.log(probs_neg)
        )

        if (
            self.gamma_pos > 0
            or self.gamma_neg > 0
        ):

            with torch.no_grad():

                pt_pos = probs_pos * targets

                pt_neg = probs_neg * (1.0 - targets)

                pt = pt_pos + pt_neg

                gamma = (
                    self.gamma_pos * targets
                    + self.gamma_neg * (1.0 - targets)
                )

                weight = (1.0 - pt).pow(gamma)

            loss_pos = loss_pos * weight
            loss_neg = loss_neg * weight

        loss = -(loss_pos + loss_neg)

        return loss.mean()
