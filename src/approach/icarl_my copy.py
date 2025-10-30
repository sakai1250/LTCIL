import torch
import warnings
import numpy as np
import time
from copy import deepcopy
from argparse import ArgumentParser
from torch.utils.data import DataLoader
import torch.nn.functional as F

from .incremental_learning import Inc_Learning_Appr
from datasets_.exemplars_dataset import ExemplarsDataset
from datasets_.exemplars_selection import override_dataset_transform


def _DAKD(pred, soft, cls_prior, T):
    # クラス不均衡度の測定とpriorの正規化
    imbalance_rat = measure_imbalance(cls_prior)
    cls_prior = torch.FloatTensor(cls_prior / np.sum(cls_prior)).cuda()
    cls_prior = cls_prior / torch.norm(cls_prior)
    
    # 分布を考慮した予測の補正（predfの修正）
    pred_new = torch.mul(pred, cls_prior) + torch.mul(soft, 1 - cls_prior)  # predf→pred に修正
    
    # ソフトマックス温度スケーリング
    pred_og = torch.log_softmax(pred / T, dim=1)
    pred_new = torch.log_softmax(pred_new / T, dim=1)
    soft_new = torch.softmax(soft / T, dim=1)
    
    # 不均衡度に応じた混合
    p_final = imbalance_rat * pred_og + (1 - imbalance_rat) * pred_new
    
    # KLダイバージェンス計算（負値を返す）
    return -1 * torch.mul(soft_new, p_final).sum() / pred_new.shape[0]


def measure_imbalance(removed_sample):
    removed_sample = [x + 0.001 for x in removed_sample]
    n = np.sum(removed_sample)
    
    H = -sum([(temp_sample/n) * np.log((temp_sample/n)) for temp_sample in removed_sample])
    return H/np.log(len(removed_sample))


class Appr(Inc_Learning_Appr):

    def __init__(self, model, device, nepochs=90, lr=0.1, lr_min=1e-6, lr_factor=10, lr_patience=5, clipgrad=10000,
                 momentum=0.9, wd=0.0001, multi_softmax=False, wu_nepochs=0, wu_lr_factor=1, fix_bn=False,
                 eval_on_train=False, logger=None, exemplars_dataset=None, lamb=1.0, T=2, lr_finetuning_factor=0.1,
                 nepochs_finetuning=0, noise_grad=False):
        super(Appr, self).__init__(model, device, nepochs, lr, lr_min, lr_factor, lr_patience, clipgrad, momentum, wd,
                                   multi_softmax, wu_nepochs, wu_lr_factor, fix_bn, eval_on_train, logger,
                                   exemplars_dataset)
        self.model_old = None
        self.lamb = lamb
        self.T = T
        self.lr_finetuning_factor = lr_finetuning_factor
        self.nepochs_finetuning = nepochs_finetuning
        self.noise_grad = noise_grad
        self.lambda_gcr = 0.1
        self.beta = 0.9
        self._train_epoch = 0
        self._finetuning_balanced = None

        have_exemplars = self.exemplars_dataset.max_num_exemplars + self.exemplars_dataset.max_num_exemplars_per_class
        if not have_exemplars:
            warnings.warn("Warning: the method is expected to use exemplars. Check the original paper.")

    @staticmethod
    def exemplars_dataset_class():
        return ExemplarsDataset

    def _train_unbalanced(self, t, trn_loader, val_loader):
        """Unbalanced training"""
        self._finetuning_balanced = False
        self._train_epoch = 0
        loader = self._get_train_loader(trn_loader, False)
        super().train_loop(t, loader, val_loader)
        return loader

    def _get_train_loader(self, trn_loader, balanced=False):
        """Modify loader to be balanced or unbalanced"""
        exemplars_ds = self.exemplars_dataset
        trn_dataset = trn_loader.dataset
        if balanced:
            indices = torch.randperm(len(trn_dataset))
            trn_dataset = torch.utils.data.Subset(trn_dataset, indices[:len(exemplars_ds)])
        ds = exemplars_ds + trn_dataset
        return DataLoader(ds, batch_size=trn_loader.batch_size,
                              shuffle=True,
                              num_workers=trn_loader.num_workers,
                              pin_memory=trn_loader.pin_memory)

    def _noise_grad(self, parameters, iteration, eta=0.3, gamma=0.55):
        """Add noise to the gradients"""
        parameters = list(filter(lambda p: p.grad is not None, parameters))
        variance = eta / ((1 + iteration) ** gamma)
        for p in parameters:
            p.grad.add_(torch.randn(p.grad.shape, device=p.grad.device) * variance)


    def train_loop(self, t, trn_loader, val_loader):
        """Contains the epochs loop"""
        if t == 0:  # First task is simple training
            super().train_loop(t, trn_loader, val_loader)
            loader = trn_loader
        else:
            loader = self._train_unbalanced(t, trn_loader, val_loader)
        # After task training： update exemplars
        self.exemplars_dataset.collect_exemplars(self.model, loader, val_loader.dataset.transform)
        if t==0:
            torch.save(self.model.state_dict(),'modeltask0gw.pt')

    def post_train_process(self, t, trn_loader):
        """Runs after training all the epochs of the task (after the train session)"""

        # Save old model to extract features later
        self.model_old = deepcopy(self.model)
        self.model_old.eval()
        self.model_old.freeze_all()
    
    def criterion(self, t, outputs, targets, outputs_old=None):
        """Returns the loss value"""
        self.prior_regularization = self.num_per_cls[self.taskidx] / np.sum(self.num_per_cls[self.taskidx])
        self.prior_regularization = torch.FloatTensor(self.prior_regularization).cuda()
        self.prior_regularization = torch.log(self.prior_regularization)
        outputs_loss = torch.cat(outputs, dim=1)
        outputs_loss += self.prior_regularization
        loss = torch.nn.functional.cross_entropy(outputs_loss, targets)
        return loss

    def criterionkd(self, t, outputs, targets, outputs_old=None):
        if t > 0 and outputs_old:
            loss = self.kd_ratio * 2 * 2 * _DAKD(torch.cat(outputs[:-1], dim=1), torch.cat(outputs_old, dim=1), self.kdprior, 2)
            return loss

    def train_epoch(self, t, trn_loader):
        """一エポックの学習を行う（改良版）"""
        self.model.train()
        if self.fix_bn and t > 0:
            self.model.freeze_bn()

        # Adaptive distillation coefficient - epoch and task dependent
        # エポックと不均衡度に応じた蒸留係数の調整
        # シグモイド関数でより滑らかな変化を実現
        if t > 0:
            epoch_progress = self._train_epoch / self.nepochs
            imbalance_factor = measure_imbalance(self.num_per_cls[t])
            lam = min(1.0, (1.0 / (1.0 + np.exp(-10 * (epoch_progress - 0.5)))) * imbalance_factor)
        else:
            lam = 0.0

        if self._train_epoch == 0:
            print(f'num params: {sum(p.numel() for p in self.model.parameters() if p.requires_grad)}')
            
            # クラス重みの改良: 分布に基づく重み付けをより洗練化
            distribution = np.array(self.num_per_cls[self.taskidx])
            min_count = np.min(distribution)
            max_count = np.max(distribution)
            
            # より効果的なクラス重み付け：指数関数的なスケーリングを使用
            if max_count > min_count:
                alpha = 0.5  # 調整パラメータ
                self.per_cls_weights = np.exp(alpha * (1 - distribution / max_count))
                self.per_cls_weights = self.per_cls_weights / np.sum(self.per_cls_weights) * len(distribution)
            else:
                self.per_cls_weights = np.ones_like(distribution)

        # Gradient consistency tracking
        if not hasattr(self, 'grad_avg'):
            self.grad_avg = {}
            self.grad_var = {}  # 勾配の分散を追跡
        
        # バッチごとの処理
        for images, targets in trn_loader:
            images = images.to(self.device)
            targets_device = targets.to(self.device)
            
            # 前のモデルからの予測（知識蒸留用）
            outputs_old = None
            if t > 0:
                with torch.no_grad():
                    outputs_old = self.model_old(images)
            
            # 現在のモデルからの予測
            outputs = self.model(images)
            
            # 損失計算：分類損失
            loss_cn = self.criterion(t, outputs, targets_device, outputs_old)
            
            # 損失計算：知識蒸留損失（タスク>0の場合）
            loss_kd = 0.0
            if t > 0:
                loss_kd = self.criterionkd(t, outputs, targets_device, outputs_old)
                
                # クラスごとのKD重みを調整
                # ターゲットのクラスIDに基づいて、マイノリティクラスの知識蒸留重みを下げる
                if hasattr(self, 'per_cls_weights'):
                    target_weights = torch.tensor([self.per_cls_weights[target.item()] 
                                                for target in targets_device], 
                                                device=self.device)
                    class_factor = torch.mean(target_weights)
                    loss_kd = loss_kd * class_factor

            # 最終的な損失（蒸留係数を乗じたKD損失を追加）
            loss = loss_cn + lam * loss_kd
                
            # 勾配計算とGCR適用
            if t > 0:
                # 以下の処理は勾配再重み付けとGCRの実装です
                
                # KD勾配の計算
                grad_kd = []
                bias_kd = []
                grad_norm_kd = []
                
                # 以前のタスクのヘッドに対するKD勾配を計算
                for j in range(len(self.model.heads) - 1):
                    temp_norm = torch.autograd.grad(loss_kd, self.model.heads[j].weight, retain_graph=True)[0]
                    grad_norm_kd.extend(torch.norm(temp_norm, dim=1).data.cpu().numpy())
                    grad_kd.append(temp_norm)
                    bias_kd.append(torch.autograd.grad(loss_kd, self.model.heads[j].bias, retain_graph=True)[0])
                
                # 分類損失の勾配計算
                grad_cn = []
                bias_cn = []
                grad_norm_cn = []
                
                for i, ele in enumerate(self.model.heads):
                    temp_norm = torch.autograd.grad(loss_cn, ele.weight, retain_graph=True)[0]
                    grad_norm_cn.extend(torch.norm(temp_norm, dim=1).data.cpu().numpy())
                    grad_cn.append(temp_norm)
                    bias_cn.append(torch.autograd.grad(loss_cn, ele.bias, retain_graph=True)[0])
                
                # 勾配ノルムの蓄積
                self.gradall += np.array(grad_norm_cn)
                
                # 勾配再重み付けの計算（改良版）
                # タスク分割に基づいて古いクラスと新しいクラスを分離
                old_classes_end = len(self.num_per_cls[t-1])
                old_temp = np.array(self.gradall[:old_classes_end])
                new_temp = np.array(self.gradall[old_classes_end:])
                
                # 重み付け係数の計算
                if len(old_temp) > 0 and len(new_temp) > 0:
                    old_min = np.min(old_temp) if np.min(old_temp) > 0 else np.mean(old_temp)
                    new_min = np.min(new_temp) if np.min(new_temp) > 0 else np.mean(new_temp)
                    
                    # 古いクラスと新しいクラスの重み付け
                    old_temp_weight = old_min / np.maximum(old_temp, 1e-8)
                    new_temp_weight = new_min / np.maximum(new_temp, 1e-8)
                    
                    # 勾配の統計を計算
                    mean_old = np.mean(old_temp)
                    mean_new = np.mean(new_temp)
                    
                    # バランス係数の調整（ImageNetにより適した値に変更）
                    gamma = 0.8 if t == 1 else 0.5  # タスク進行によって調整
                    
                    # 重み付け係数の調整
                    rs_old = min(1.2, max(0.8, mean_new / (mean_old + 1e-8)))
                    rs_new = min(1.5, max(0.5, (mean_old / (mean_new + 1e-8)) * gamma))
                    
                    # 最終的な重み付け
                    old_temp_weight = old_temp_weight * rs_old
                    new_temp_weight = new_temp_weight * rs_new
                    
                    # 全体の重み配列の更新
                    self.grad_weight = []
                    self.grad_weight.extend(old_temp_weight.tolist())
                    self.grad_weight.extend(new_temp_weight.tolist())
                    self.grad_weight = np.array(self.grad_weight)
                else:
                    # 1タスク目や異常ケースの場合
                    self.grad_weight = np.ones_like(self.gradall)
                
                # 勾配のマグニチュード調整（新旧タスク間のバランス）
                grad_both = []
                for k in range(len(grad_norm_cn)):
                    class_idx = k
                    weight = self.grad_weight[class_idx] if class_idx < len(self.grad_weight) else 1.0
                    grad_both.append(weight * grad_norm_cn[k])
                
                # KD勾配と分類勾配のバランス係数
                ratio_kd = min(2.0, max(0.5, np.linalg.norm(grad_both) / (np.linalg.norm(grad_norm_kd) + 1e-8)))
                
                # 勾配の直接操作による再重み付け
                self.optimizer.zero_grad()
                loss.backward()
                
                # ヘッドごとの勾配再重み付け
                idx_grad = 0
                for i in range(len(self.model.heads)):
                    for j in range(self.model.heads[i].weight.shape[0]):
                        if i == len(self.model.heads) - 1:
                            # 新タスクのヘッド：KD勾配なし
                            grad_temp_sum = self.grad_weight[j + idx_grad] * grad_cn[i][j, :]
                        else:
                            # 既存タスクのヘッド：KD勾配と分類勾配の両方を適用
                            grad_temp_sum = self.grad_weight[j + idx_grad] * grad_cn[i][j, :] + ratio_kd * grad_kd[i][j, :]
                        
                        # 勾配の更新
                        self.model.heads[i].weight.grad[j, :] = grad_temp_sum
                    
                    # バイアス項の勾配も同様に処理
                    for j in range(len(self.model.heads[i].bias)):
                        if i == len(self.model.heads) - 1:
                            grad_temp_sum = self.grad_weight[j + idx_grad] * bias_cn[i][j]
                        else:
                            grad_temp_sum = self.grad_weight[j + idx_grad] * bias_cn[i][j] + ratio_kd * bias_kd[i][j]
                        
                        self.model.heads[i].bias.grad[j] = grad_temp_sum
                    
                    idx_grad += self.model.heads[i].weight.shape[0]
                
                # 勾配一貫性正則化（GCR）の強化
                lambda_gcr = 0.15  # ImageNetには少し強めの正則化
                beta = 0.85  # 移動平均の係数をImageNetに最適化
                
                # 全パラメータに対するGCR適用
                for p in self.model.parameters():
                    if p.requires_grad and p.grad is not None:
                        key = id(p)
                        grad_current = p.grad.detach()
                        
                        # 初期化
                        if key not in self.grad_avg:
                            self.grad_avg[key] = torch.zeros_like(grad_current)
                            self.grad_var[key] = torch.zeros_like(grad_current)
                        
                        # 勾配分散の更新（適応型GCRのため）
                        grad_diff = grad_current - self.grad_avg[key]
                        self.grad_var[key] = beta * self.grad_var[key] + (1 - beta) * grad_diff.pow(2)
                        
                        # 適応型GCRペナルティ：分散が大きい部分は緩和
                        var_factor = 1.0 / (1.0 + torch.sqrt(self.grad_var[key] + 1e-8))
                        penalty = lambda_gcr * grad_diff * var_factor
                        
                        # 勾配にGCRペナルティを追加
                        p.grad.add_(penalty)
                        
                        # 勾配の移動平均を更新
                        self.grad_avg[key] = beta * self.grad_avg[key] + (1 - beta) * grad_current
            
            else:
                # タスク0の処理（最初のタスク）
                self.optimizer.zero_grad()
                loss.backward()
                
                # 勾配ノルムの計算
                grad_norm = []
                for ele in self.model.heads:
                    if ele.weight.grad is not None:
                        grad_norm.extend(torch.norm(ele.weight.grad, dim=1).data.cpu().numpy())
                
                # 勾配の累積
                if len(grad_norm) > 0:
                    self.gradall += np.array(grad_norm)
                    
                    # クラスバランス比の計算
                    min_grad = np.min(self.gradall) if np.min(self.gradall) > 0 else np.mean(self.gradall)
                    self.grad_weight = min_grad / np.maximum(self.gradall, 1e-8)
                    
                    # 勾配の再重み付け
                    idx_grad = 0
                    for i in range(len(self.model.heads)):
                        if self.model.heads[i].weight.grad is not None:
                            for j in range(self.model.heads[i].weight.shape[0]):
                                weight_idx = j + idx_grad
                                if weight_idx < len(self.grad_weight):
                                    self.model.heads[i].weight.grad[j, :] = self.model.heads[i].weight.grad[j, :] * self.grad_weight[weight_idx]
                            
                            for j in range(len(self.model.heads[i].bias)):
                                weight_idx = j + idx_grad
                                if weight_idx < len(self.grad_weight):
                                    self.model.heads[i].bias.grad[j] = self.model.heads[i].bias.grad[j] * self.grad_weight[weight_idx]
                            
                            idx_grad += self.model.heads[i].weight.shape[0]

            # 勾配のクリップ
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipgrad)
            
            # 勾配ノイズの追加（オプション）
            if self.noise_grad:
                noise_strength = 0.2 / (1 + 0.1 * self._train_epoch)  # エポックに応じて減衰
                self._noise_grad(self.model.parameters(), self._train_epoch, eta=noise_strength)
            
            # パラメータ更新
            self.optimizer.step()
        
        # エポックカウンタの更新
        self._train_epoch += 1