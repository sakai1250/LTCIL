import torch
from torch import nn
from copy import deepcopy


class LLL_Net(nn.Module):
    """Basic class for implementing networks"""

    def __init__(self, model, remove_existing_head=False):
        head_var = model.head_var
        assert type(head_var) == str
        assert not remove_existing_head or hasattr(model, head_var), \
            "Given model does not have a variable called {}".format(head_var)
        assert not remove_existing_head or type(getattr(model, head_var)) in [nn.Sequential, nn.Linear], \
            "Given model's head {} does is not an instance of nn.Sequential or nn.Linear".format(head_var)
        super(LLL_Net, self).__init__()

        self.model = model
        last_layer = getattr(self.model, head_var)

        if remove_existing_head:
            if type(last_layer) == nn.Sequential:
                self.out_size = last_layer[-1].in_features
                # strips off last linear layer of classifier
                del last_layer[-1]
            elif type(last_layer) == nn.Linear:
                self.out_size = last_layer.in_features
                # converts last layer into identity
                # setattr(self.model, head_var, nn.Identity())
                # WARNING: this is for when pytorch version is <1.2
                setattr(self.model, head_var, nn.Sequential())
        else:
            self.out_size = last_layer.out_features

        self.heads = nn.ModuleList()
        self.task_cls = []
        self.task_offset = []
        self._initialize_weights()

    def add_head(self, num_outputs):
        """Add a new head with the corresponding number of outputs. Also update the number of classes per task and the
        corresponding offsets
        """
        self.heads.append(nn.Linear(self.out_size, num_outputs))
        # we re-compute instead of append in case an approach makes changes to the heads
        self.task_cls = torch.tensor([head.out_features for head in self.heads])
        self.task_offset = torch.cat([torch.LongTensor(1).zero_(), self.task_cls.cumsum(0)[:-1]])


    def re_init_head(self, taskcla, t):
        """Add a new head with the corresponding number of outputs. Also update the number of classes per task and the
        corresponding offsets
        """
        self.heads = nn.ModuleList()
        for i in range(t+1):
            self.heads.append(nn.Linear(self.out_size, taskcla[i][1]))
        # we re-compute instead of append in case an approach makes changes to the heads
        self.task_cls = torch.tensor([head.out_features for head in self.heads])
        self.task_offset = torch.cat([torch.LongTensor(1).zero_(), self.task_cls.cumsum(0)[:-1]])


    def forward(self, x, return_features=False):
        """Applies the forward pass

        Simplification to work on multi-head only -- returns all head outputs in a list
        Args:
            x (tensor): input images
            return_features (bool): return the representations before the heads
        """
        x = self.model(x)
        #print(x.size())
        assert (len(self.heads) > 0), "Cannot access any head"
        y = []
        for head in self.heads:
            y.append(head(x))
        if return_features:
            return y, x
        else:
            return y
        
    def features(self, x, return_features=False):
        """Applies the forward pass

        Simplification to work on multi-head only -- returns all head outputs in a list
        Args:
            x (tensor): input images
            return_features (bool): return the representations before the heads
        """
        x = self.model.features(x)
        
        return x

    def get_copy(self):
        """Get weights from the model"""
        return deepcopy(self.state_dict())

    def set_state_dict(self, state_dict):
        """Load weights into the model"""
        self.load_state_dict(deepcopy(state_dict))
        return

    def freeze_all(self):
        """Freeze all parameters from the model, including the heads"""
        for param in self.parameters():
            param.requires_grad = False

    def freeze_backbone(self):
        """Freeze all parameters from the main model, but not the heads"""
        for param in self.model.parameters():
            param.requires_grad = False

    def freeze_bn(self):
        """Freeze all Batch Normalization layers from the model and use them in eval() mode"""
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def _initialize_weights(self):
        """Initialize weights using different strategies"""
        # TODO: add different initialization strategies
        pass

    @torch.no_grad()
    def l1_based_growth(self):
        # 1. モデル本体を更新 (チャンネル数などが増える)
        self.model = self.model.l1_based_growth()

        # 2. 新しいmodelの最終層が何かを見てout_sizeを取得
        last_layer = getattr(self.model, self.model.head_var)
        if isinstance(last_layer, nn.Linear):
            self.out_size = last_layer.out_features
           # print(f"out_size: {self.out_size}")
        elif isinstance(last_layer, nn.Sequential) and len(last_layer) > 0 and isinstance(last_layer[-1], nn.Linear):
            self.out_size = last_layer[-1].out_features

        # 3. 今あるheadsを退避しておく
        old_heads = deepcopy(self.heads)

        # 4. headsを再構築
        #    古いheadの重みをできる限りコピーしつつ、in_featuresが増えた分などは新規初期化する
        self.heads = nn.ModuleList()
        for old_head in old_heads:
            num_outputs = old_head.out_features  # 旧ヘッドが対応していたクラス数
            new_head = nn.Linear(self.out_size, num_outputs)

            # ======== 以下が「重みコピー」の肝になる部分 ========
            old_in_dim = old_head.in_features
            new_in_dim = new_head.in_features

            # どこまで重みをコピーできるか、重なる次元数をとる
            overlap_in_dim = min(old_in_dim, new_in_dim)

            # 重なる部分はコピー
            new_head.weight[:, :overlap_in_dim].copy_(old_head.weight[:, :overlap_in_dim])

            # in_featuresが増えた場合、その増分をコピー(重みのL1ノルムが大きい次元を選択)
            if new_in_dim > old_in_dim:
                # idx = torch.topk(torch.norm(abs(old_head.weight), p=1, dim=1), k=overlap_in_dim).indices
                idx = torch.topk(old_head.weight.grad.sum(0), k=overlap_in_dim).indices
                new_head.weight[:, :overlap_in_dim].copy_(old_head.weight[:, idx])

            # bias はとりあえず全部コピー(出力次元は変わってない想定)
            new_head.bias.copy_(old_head.bias)
            # ======== コピー処理ここまで ========

            # 新しいheadを追加
            self.heads.append(new_head)

        # 5. self.task_clsやoffsetも再更新
        self.task_cls = torch.tensor([head.out_features for head in self.heads])
        self.task_offset = torch.cat([
            torch.LongTensor(1).zero_(),
            self.task_cls.cumsum(0)[:-1]
        ])
        self.heads.to(self.model.conv1.weight.device)

    @torch.no_grad()
    def l1_based_prune(self):
        # 1. backbone model（本体）の更新
        self.model = self.model.l1_based_prune()

        # 2. 更新後のモデルの最終層から out_size（出力サイズ）を取得
        last_layer = getattr(self.model, self.model.head_var)
        if isinstance(last_layer, nn.Linear):
            self.out_size = last_layer.out_features
        elif isinstance(last_layer, nn.Sequential) and len(last_layer) > 0 and isinstance(last_layer[-1], nn.Linear):
            self.out_size = last_layer[-1].out_features
        else:
            raise NotImplementedError(f"Unsupported head type: {type(last_layer)}")

        # 3. 現在の head 層を退避しておく
        old_heads = deepcopy(self.heads)

        # 4. head 層を新しい out_size に合わせて再構築する
        self.heads = nn.ModuleList()
        for old_head in old_heads:
            num_outputs = old_head.out_features  # 旧 head が対応していたクラス数
            new_head = nn.Linear(self.out_size, num_outputs)

            old_in_dim = old_head.in_features
            new_in_dim = new_head.in_features

            if new_in_dim < old_in_dim:
                # プルーニングの場合、new_in_dim が減少するので、
                # 旧 head の weight（shape: [num_outputs, old_in_dim]）から
                # 入力次元（列）の L1 norm を計算し、上位 new_in_dim 個を選ぶ
                # norms = torch.norm(old_head.weight, p=1, dim=0)
                idx = torch.topk(old_head.weight.grad.sum(0), k=new_in_dim).indices
                # 選んだインデックスの順序を元の順序に保つためソート
                idx_sorted = torch.sort(idx).values
                new_head.weight.copy_(old_head.weight[:, idx_sorted])
            elif new_in_dim == old_in_dim:
                # サイズが同じならそのままコピー
                new_head.weight.copy_(old_head.weight)
            else:
                # 万一 new_in_dim が増える場合（通常は起こらない）
                overlap_in_dim = min(old_in_dim, new_in_dim)
                new_head.weight[:, :overlap_in_dim].copy_(old_head.weight[:, :overlap_in_dim])
            
            # bias は出力次元が変わらないのでそのままコピー
            new_head.bias.copy_(old_head.bias)

            self.heads.append(new_head)

        # 5. タスクごとのクラス数やオフセットを再計算する
        self.task_cls = torch.tensor([head.out_features for head in self.heads])
        self.task_offset = torch.cat([
            torch.LongTensor(1).zero_(),
            self.task_cls.cumsum(0)[:-1]
        ])
        self.heads.to(self.model.conv1.weight.device)
