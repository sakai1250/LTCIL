# === DGR + ω-Based Replay + ω-Based T Scaling DAKD ===
import torch
import warnings
import numpy as np
import time
from copy import deepcopy
from argparse import ArgumentParser
from torch.utils.data import DataLoader
from torch.nn import functional as F

from .incremental_learning import Inc_Learning_Appr
from datasets_.exemplars_dataset import ExemplarsDataset


def compute_omega(N_c, R_c):
    N_c = np.array(N_c)
    R_c = np.array(R_c)
    omega = N_c / (N_c + R_c + 1e-6)
    return omega


def allocate_replay_memory(omega, total_budget):
    omega = omega / omega.sum()
    alloc = (omega * total_budget).astype(int)
    while alloc.sum() < total_budget:
        alloc[np.argmax(omega)] += 1
    return alloc


def _DAKD_omega(pred, soft, cls_prior, T_vec):
    # pred, soft: (B, C)
    # T_vec: (B, 1)
    cls_prior = cls_prior / np.sum(cls_prior)
    cls_prior = cls_prior / np.linalg.norm(cls_prior)
    cls_prior = torch.FloatTensor(cls_prior).cuda()
    pred_new = torch.mul(pred, cls_prior) + torch.mul(soft, 1 - cls_prior)

    pred_og = torch.log_softmax(pred / T_vec, dim=1)
    pred_new = torch.log_softmax(pred_new / T_vec, dim=1)
    soft_new = torch.softmax(soft / T_vec, dim=1)
    p_final = pred_og * 0.5 + pred_new * 0.5  # average version
    return -1 * torch.mul(soft_new, p_final).sum() / pred_new.shape[0]


class Appr(Inc_Learning_Appr):

    def __init__(self, model, device, nepochs=90, lr=0.1, lr_min=1e-6, lr_factor=10, lr_patience=5, clipgrad=10000,
                 momentum=0.9, wd=0.0001, multi_softmax=False, wu_nepochs=0, wu_lr_factor=1, fix_bn=False,
                 eval_on_train=False, logger=None, exemplars_dataset=None, lamb=0.1, T=2):
        super(Appr, self).__init__(model, device, nepochs, lr, lr_min, lr_factor, lr_patience, clipgrad, momentum, wd,
                                   multi_softmax, wu_nepochs, wu_lr_factor, fix_bn, eval_on_train, logger,
                                   exemplars_dataset)
        self.model_old = None
        self.lamb = lamb
        self.T = T

    @staticmethod
    def exemplars_dataset_class():
        return ExemplarsDataset

    def train_loop(self, t, trn_loader, val_loader):
        # === compute omega ===
        if t > 0:
            R_c = np.array(self.kdprior)
            N_c = np.array(self.num_per_cls[t][:len(R_c)])
            self.omega = compute_omega(N_c, R_c)

        super().train_loop(t, trn_loader, val_loader)

        # === dynamic replay allocation ===
        # if t > 0 and hasattr(self.exemplars_dataset, 'update_with_allocation'):
        #     alloc = allocate_replay_memory(self.omega, self.exemplars_dataset.max_num_exemplars)
        #     self.exemplars_dataset.update_with_allocation(alloc)
        # else:
        self.exemplars_dataset.collect_exemplars(self.model, trn_loader, val_loader.dataset.transform)

    def post_train_process(self, t, trn_loader):
        self.model_old = deepcopy(self.model)
        self.model_old.eval()
        self.model_old.freeze_all()

    def train_epoch(self, t, trn_loader):
        self.model.train()
        if self.fix_bn and t > 0:
            self.model.freeze_bn()

        for images, targets in trn_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)
            outputs = self.model(images)
            outputs_old = None
            if t > 0:
                outputs_old = self.model_old(images)
            loss = self.criterion(t, outputs, targets, outputs_old)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            self.optimizer.step()
            
    def criterion(self, t, outputs, targets, outputs_old=None):
        prior = self.num_per_cls[self.taskidx] / np.sum(self.num_per_cls[self.taskidx])
        prior = torch.FloatTensor(np.log(prior + 1e-6)).to(self.device)
        logits = torch.cat(outputs, dim=1) + prior
        loss = F.cross_entropy(logits, targets)

        if t > 0 and outputs_old is not None:
            logits_new = torch.cat(outputs[:-1], dim=1)
            logits_old = torch.cat(outputs_old, dim=1)
            
            targets_offset = targets - self.model.task_offset[t]
            T_c = 1.0 + 2.0 * self.omega  # shape = [#classes this task]
           # T_batch = torch.tensor(T_c[targets_offset.cpu().numpy()]).to(self.device).unsqueeze(1)
            # 一時的にこうしてみる（元に戻す）
            T_batch = torch.ones_like(targets).float().to(self.device).unsqueeze(1)

            kd_loss = _DAKD_omega(logits_new, logits_old, self.kdprior, T_batch)
            loss += self.lamb * kd_loss
        return loss


    def train(self, t, trn_loader, val_loader, num_per_cls):
        self.num_per_cls = num_per_cls
        self.taskidx = t

        if t > 0:
            removed_sample = []
            original_sample = []
            idx = 0
            for i in range(t):
                temp_current = np.array(self.num_per_cls[self.taskidx])[idx:len(self.num_per_cls[i])]
                temp_og = np.array(self.num_per_cls[i])[idx:len(self.num_per_cls[i])]
                temp_diff = temp_og - temp_current
                removed_sample.extend(temp_diff.tolist())
                original_sample.extend(temp_og.tolist())
                idx = len(self.num_per_cls[i])
            removed_sample = np.array(removed_sample)
            self.kdprior = removed_sample
            self.og_data = original_sample

        self.pre_train_process(t, trn_loader)
        self.train_loop(t, trn_loader, val_loader)
        self.post_train_process(t, trn_loader)
