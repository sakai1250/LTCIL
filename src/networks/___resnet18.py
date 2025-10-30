# import torch.nn as nn
# import torch
# __all__ = ['resnet18']


# def conv3x3(in_planes, out_planes, stride=1):
#     """3x3 convolution with padding"""
#     return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


# class BasicBlock(nn.Module):
#     expansion = 1

#     def __init__(self, inplanes, planes, stride=1, downsample=None):
#         super(BasicBlock, self).__init__()
#         self.conv1 = conv3x3(inplanes, planes, stride)
#         self.bn1 = nn.BatchNorm2d(planes)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = conv3x3(planes, planes)
#         self.bn2 = nn.BatchNorm2d(planes)
#         self.downsample = downsample
#         self.stride = stride

#     def forward(self, x):
#         residual = x
#         out = self.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         if self.downsample is not None:
#             residual = self.downsample(x)
#         out += residual
#         return self.relu(out)


# class Bottleneck(nn.Module):
#     expansion = 4

#     def __init__(self, inplanes, planes, stride=1, downsample=None):
#         super(Bottleneck, self).__init__()
#         self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(planes)
#         self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(planes)
#         self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
#         self.bn3 = nn.BatchNorm2d(planes * self.expansion)
#         self.relu = nn.ReLU(inplace=True)
#         self.downsample = downsample
#         self.stride = stride

#     def forward(self, x):
#         residual = x
#         out = self.relu(self.bn1(self.conv1(x)))
#         out = self.relu(self.bn2(self.conv2(out)))
#         out = self.bn3(self.conv3(out))
#         if self.downsample is not None:
#             residual = self.downsample(x)
#         out += residual
#         return self.relu(out)


# class ResNet(nn.Module):

#     def __init__(self, block, layers, num_classes=10, c1=16, c2=32, c3=64,
#         num_to_grow={'conv1': 0, 'conv2': 0, 'conv3': 0},
#         num_to_prune={'conv1': 0, 'conv2': 0, 'conv3': 0},
#         grow=True, prune=True):
#         super(ResNet, self).__init__()
        
#         if grow:
#             c1 += num_to_grow['conv1']
#             c2 += num_to_grow['conv2']
#             c3 += num_to_grow['conv3']
#             self.inplanes = c1
#             self.conv1 = nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False)
#             self.bn1 = nn.BatchNorm2d(c1)
#             self.relu = nn.ReLU(inplace=True)
#             self.layer1 = self._make_layer(block, c1, layers[0])
#             self.layer2 = self._make_layer(block, c2, layers[1], stride=2)
#             self.layer3 = self._make_layer(block, c3, layers[2], stride=2)
#             self.avgpool = nn.AvgPool2d(8, stride=1)
#             # last classifier layer (head) with as many outputs as classes
#             self.fc = nn.Linear(c3 * block.expansion, num_classes)
#             # and `head_var` with the name of the head, so it can be removed when doing incremental learning experiments
#             self.head_var = 'fc'

#             for m in self.modules():
#                 if isinstance(m, nn.Conv2d):
#                     nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 elif isinstance(m, nn.BatchNorm2d):
#                     nn.init.constant_(m.weight, 1)
#                     nn.init.constant_(m.bias, 0)
#         if prune:
#             c1 -= num_to_prune['conv1']
#             c2 -= num_to_prune['conv2']
#             c3 -= num_to_prune['conv3']
#             self.inplanes = c1
#             self.conv1 = nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False)
#             self.bn1 = nn.BatchNorm2d(c1)
#             self.relu = nn.ReLU(inplace=True)
#             self.layer1 = self._make_layer(block, c1, layers[0])
#             self.layer2 = self._make_layer(block, c2, layers[1], stride=2)
#             self.layer3 = self._make_layer(block, c3, layers[2], stride=2)
#             self.avgpool = nn.AvgPool2d(8, stride=1)
#             # last classifier layer (head) with as many outputs as classes
#             self.fc = nn.Linear(c3 * block.expansion, num_classes)
#             # and `head_var` with the name of the head, so it can be removed when doing incremental learning experiments
#             self.head_var = 'fc'

#             for m in self.modules():
#                 if isinstance(m, nn.Conv2d):
#                     nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 elif isinstance(m, nn.BatchNorm2d):
#                     nn.init.constant_(m.weight, 1)
#                     nn.init.constant_(m.bias, 0)
#         self.num_classes = num_classes
#         self.c1 = c1
#         self.c2 = c2
#         self.c3 = c3
#         self.c4 = c3 * block.expansion
#         self.num_to_grow = num_to_grow
#         self.num_to_prune = num_to_prune


#     def _make_layer(self, block, planes, blocks, stride=1):
#         downsample = None
#         if stride != 1 or self.inplanes != planes * block.expansion:
#             downsample = nn.Sequential(
#                 nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(planes * block.expansion),
#             )
#         layers = []
#         layers.append(block(self.inplanes, planes, stride, downsample))
#         self.inplanes = planes * block.expansion
#         for i in range(1, blocks):
#             layers.append(block(self.inplanes, planes))
#         return nn.Sequential(*layers)

#     def forward(self, x):
#         x = self.relu(self.bn1(self.conv1(x)))
#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.avgpool(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x
    
#     def features(self, x):
#         x = self.relu(self.bn1(self.conv1(x)))
#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.avgpool(x)
#         x = x.view(x.size(0), -1)
#         return x

#     @torch.no_grad()
#     def l1_based_growth(self):
#         self.eval()
#         device = self.conv1.weight.device
#         new_net = ResNet(num_classes=self.num_classes,
#                         block=BasicBlock,
#                         layers=[5, 5, 5],
#                         c1=self.c1, c2=self.c2, c3=self.c3,
#                         num_to_grow=self.num_to_grow,
#                         num_to_prune=self.num_to_prune,
#                         grow=True, prune=False)
        
#         for name, module in self.named_modules():
#             if isinstance(module, nn.Conv2d):
#                 new_module = dict(new_net.named_modules())[name]
#                 if new_module.weight.shape[0] > module.weight.shape[0]:  # 出力チャンネルが増加
#                     new_module.weight[:module.weight.shape[0], :module.weight.shape[1]].copy_(module.weight)
#                     if module.weight is not None:
#                         # idx = torch.topk(abs(module.weight).sum((1,2,3)), k=new_module.weight.shape[0] - module.weight.shape[0])[1]
#                         idx = torch.topk(module.weight.grad.sum((1,2,3)), k=new_module.weight.shape[0] - module.weight.shape[0])[1]
#                         new_module.weight[module.weight.shape[0]:, :module.weight.shape[1]].copy_(module.weight[idx])
#                     else:
#                         # he init
#                         new_module.weight[module.weight.shape[0]:, :module.weight.shape[1]].normal_(0, (2/module.weight.shape[1])**0.5)
#                 elif new_module.weight.shape[1] > module.weight.shape[1]:  # 入力チャンネルが増加
#                     new_module.weight[:, :module.weight.shape[1]].copy_(module.weight)
#                     if module.weight is not None:
#                         # idx = torch.topk(abs(module.weight).sum((0,2,3)), k=new_module.weight.shape[1] - module.weight.shape[1])[1]
#                         idx = torch.topk(module.weight.grad.sum((0,2,3)), k=new_module.weight.shape[1] - module.weight.shape[1])[1]
#                         new_module.weight[:, module.weight.shape[1]:].copy_(module.weight[:, idx])
#                     else:    
#                         # he init
#                         new_module.weight[:, module.weight.shape[1]:].normal_(0, (2/module.weight.shape[0])**0.5)
#                 else:
#                     new_module.weight.copy_(module.weight)
#                 # re-scale the weights
#                 new_module.weight *= (new_module.weight.shape[0] / module.weight.shape[0]) * (new_module.weight.shape[1] / module.weight.shape[1])
            
#             elif isinstance(module, nn.BatchNorm2d):
#                 new_module = dict(new_net.named_modules())[name]
#                 if new_module.num_features > module.num_features:
#                     if module.weight is not None:
#                         new_module.weight[:module.num_features].copy_(module.weight)
#                         new_module.bias[:module.num_features].copy_(module.bias)
                        
#                         new_module.running_mean[:module.num_features].copy_(module.running_mean)
#                         new_module.running_var[:module.num_features].copy_(module.running_var)
#                     else:
#                         # he init
#                         new_module.weight[module.num_features:].normal_(0, 1)
#                         new_module.bias[module.num_features:].zero_()
#                         new_module.running_mean[module.num_features:].zero_()
#                         new_module.running_var[module.num_features:].fill_(1)
#                 else:
#                     new_module.weight.copy_(module.weight)
#                     new_module.bias.copy_(module.bias)
#                     new_module.running_mean.copy_(module.running_mean)
#                     new_module.running_var.copy_(module.running_var)
#                 # re-scale the weights
#                 new_module.weight *= (new_module.num_features / module.num_features)
#                 new_module.bias *= (new_module.num_features / module.num_features)
                
#             elif isinstance(module, nn.Linear):
#                 new_module = dict(new_net.named_modules())[name]
#                 if new_module.in_features > module.in_features:
#                     # idx = torch.topk(abs(module.weight).sum(0), k=new_module.in_features - module.in_features, largest=False).indices
#                     idx = torch.topk(module.weight.grad.sum(0), k=new_module.in_features - module.in_features, largest=False).indices
#                     new_module.weight[:, :module.in_features].copy_(module.weight)
#                 else:
#                     new_module.weight.copy_(module.weight)
#                 new_module.bias.copy_(module.bias)
                
#                 # re-scale the weights
#                 new_module.weight *= (new_module.in_features / module.in_features)
#                 new_module.bias *= (new_module.in_features / module.in_features)
        
#         new_net.to(device)
#         new_net.train()
#         return new_net

#     @torch.no_grad()
#     def l1_based_prune(self):
#         self.eval()
#         device = self.conv1.weight.device
#         new_net = ResNet(num_classes=self.num_classes,
#                         block=BasicBlock,
#                         layers=[5, 5, 5],
#                         c1=self.c1, c2=self.c2, c3=self.c3,
#                         num_to_prune=self.num_to_prune,
#                         num_to_grow=self.num_to_grow,
#                         grow=False, prune=True)
        
#         for name, module in self.named_modules():
#             if isinstance(module, nn.Conv2d):
#                 new_module = dict(new_net.named_modules())[name]
#                 if new_module.weight.shape != module.weight.shape:
#                     if new_module.weight.shape[0] < module.weight.shape[0]:  # 出力チャンネルが減少
#                         if module.weight is not None:
#                             # idx = torch.topk(module.weight.sum((1,2,3)), k=new_module.weight.shape[0])[1]
#                             idx = torch.topk(module.weight.grad.sum((1,2,3)), k=new_module.weight.shape[0])[1]
#                             new_module.weight.copy_(module.weight[idx, :new_module.weight.shape[1]])
#                         else:
#                             new_module.weight.copy_(module.weight[:new_module.weight.shape[0], :new_module.weight.shape[1]])
                        
#                     if new_module.weight.shape[1] < module.weight.shape[1]:  # 入力チャンネルが減少
#                         if module.weight is not None:
#                             # idx = torch.topk(module.weight.sum((0,2,3)), k=new_module.weight.shape[1])[1]
#                             idx = torch.topk(module.weight.grad.sum((0,2,3)), k=new_module.weight.shape[1])[1]
#                             new_module.weight.copy_(module.weight[:new_module.weight.shape[0], idx])
#                         else:
#                             new_module.weight.copy_(module.weight[:new_module.weight.shape[0], :new_module.weight.shape[1]])
#                     # re-scale the weights
#                     new_module.weight *= (new_module.weight.shape[0] / module.weight.shape[0]) * (new_module.weight.shape[1] / module.weight.shape[1])
#                 else:
#                     new_module.weight.copy_(module.weight)
                    
#             elif isinstance(module, nn.BatchNorm2d):
#                 new_module = dict(new_net.named_modules())[name]
#                 if new_module.num_features < module.num_features:
#                     new_module.weight.copy_(module.weight[:new_module.num_features])
#                     new_module.bias.copy_(module.bias[:new_module.num_features])
                    
#                     new_module.running_mean.copy_(module.running_mean[:new_module.num_features])
#                     new_module.running_var.copy_(module.running_var[:new_module.num_features])
#                 else:
#                     new_module.weight.copy_(module.weight)
#                     new_module.bias.copy_(module.bias)
#                     new_module.running_mean.copy_(module.running_mean)
#                     new_module.running_var.copy_(module.running_var)
#                 # re-scale the weights
#                 new_module.weight *= (new_module.num_features / module.num_features)
#                 new_module.bias *= (new_module.num_features / module.num_features)
                
#             elif isinstance(module, nn.Linear):
#                 new_module = dict(new_net.named_modules())[name]
#                 if new_module.in_features < module.in_features:
#                    # input(new_module.weight.shape, module.weight.shape)
#                     # idx = torch.topk(abs(module.weight).sum(0), k=new_module.in_features).indices
#                     idx = torch.topk(module.weight.grad.sum(0), k=new_module.in_features).indices
#                     new_module.weight.copy_(module.weight[:, idx])
#                 else:
#                     new_module.weight.copy_(module.weight)
#                 new_module.bias.copy_(module.bias)
                
#                 # re-scale the weights
#                 new_module.weight *= (new_module.in_features / module.in_features)
#                 new_module.bias *= (new_module.in_features / module.in_features)
#         new_net.to(device)
#         new_net.train()
#         return new_net



# def resnet18(pretrained=False, **kwargs):
#     if pretrained:
#         raise NotImplementedError
#     # change n=3 for ResNet-20, and n=9 for ResNet-56
#     n = 3
#     model = ResNet(BasicBlock, [n, n, n], **kwargs)
#     return model
