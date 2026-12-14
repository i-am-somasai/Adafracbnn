'''
Reference:
    https://github.com/akamaster/pytorch_resnet_cifar10

Properly implemented ResNet-s for CIFAR10 as described in paper [1].
The implementation and structure of this file is hugely influenced by [2]
which is implemented for ImageNet and doesn't have option A for identity.
Moreover, most of the implementations on the web is copy-paste from
torchvision's resnet and has wrong number of params.
Proper ResNet-s for CIFAR10 (for fair comparision and etc.) has following
number of layers and parameters:
name      | layers | params
ResNet20  |    20  | 0.27M
ResNet32  |    32  | 0.46M
ResNet44  |    44  | 0.66M
ResNet56  |    56  | 0.85M
ResNet110 |   110  |  1.7M
ResNet1202|  1202  | 19.4m
which this implementation indeed has.
Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
[2] https://github.com/pytorch/vision/blob/master/torchvision/models/resnet.py
If you use this implementation in you work, please don't forget to mention the
author, Yerlan Idelbayev.
'''
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append('../')
import utils.quantization as q
from utils.hls_cost import get_hls_tile_costs_by_layer


__all__ = ['ResNet', 'resnet20']

def _weights_init(m):
    classname = m.__class__.__name__
    #print(classname)
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)

class BasicBlock(nn.Module):
    '''
    Proposed ReActNet model variant.
    For details, please refer to our paper:
        https://arxiv.org/abs/2012.12206
    '''
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, adaptive_pg=False, target_sparsity=0.15,
                 tile_gates=False, tile_gate_init=None):
        super(BasicBlock, self).__init__()

        self.rprelu1 = q.RPReLU(in_channels=planes)
        self.rprelu2 = q.RPReLU(in_channels=planes)

        self.conv1 = q.PGBinaryConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False,
                                      adaptive_pg=adaptive_pg, target_sparsity=target_sparsity,
                                      tile_gates=tile_gates, tile_gate_init=tile_gate_init)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = q.PGBinaryConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False,
                                      adaptive_pg=adaptive_pg, target_sparsity=target_sparsity,
                                      tile_gates=tile_gates, tile_gate_init=tile_gate_init)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                    nn.AvgPool2d(kernel_size=2, stride=2),
                    LambdaLayer(lambda x: torch.cat((x, x), dim=1)),
            )

        self.binarize = q.QuantSign.apply
        self.bn3 = nn.BatchNorm2d(planes)
        self.bn4 = nn.BatchNorm2d(planes)

    def forward(self, x):
        x = self.rprelu1(self.bn1(self.conv1(self.binarize(x)))) + self.shortcut(x)
        x = self.bn3(x)
        x = self.rprelu2(self.bn2(self.conv2(self.binarize(x)))) + x
        x = self.bn4(x)
        return x


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, batch_size=128, num_gpus=1, 
                 adaptive_pg=False, target_sparsity=0.15,
                 tile_gates=False, tile_gate_init=None,
                 budget_mode="channels", target_active_cycles=None):
        super(ResNet, self).__init__()
        if budget_mode not in ("channels", "cycles"):
            raise ValueError(f"Unsupported budget_mode={budget_mode!r}; expected 'channels' or 'cycles'")
        if adaptive_pg and budget_mode == "cycles" and target_active_cycles is None:
            raise ValueError("target_active_cycles is required when budget_mode='cycles'")

        self.in_planes = 16
        self.adaptive_pg = adaptive_pg
        self.target_sparsity = target_sparsity
        self.tile_gates = bool(tile_gates)
        self.tile_gate_init = tile_gate_init
        self.budget_mode = budget_mode
        self.target_active_cycles = target_active_cycles
        self._hls_tile_costs_by_layer = (
            get_hls_tile_costs_by_layer() if (adaptive_pg and budget_mode == "cycles") else None
        )

        ''' 
        IMPORTANT: This model uses a binary input encoder that expects 
        unnormalized inputs in range [0, 1]. Do NOT apply ImageNet normalization!
        The encoder will convert [0,1] inputs to thermometer-coded binary representations.
        '''
        self.conv1 = q.BinaryConv2d(96, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)

        """ N = batch_size / num_gpus """
        assert batch_size % num_gpus == 0, \
            "Given batch size cannot evenly distributed to available gpus."
        N = batch_size // num_gpus
        self.encoder = q.InputEncoder(input_size=(N,3,32,32), resolution=8)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, 
                              adaptive_pg=self.adaptive_pg, target_sparsity=self.target_sparsity,
                              tile_gates=self.tile_gates, tile_gate_init=self.tile_gate_init))
            self.in_planes = planes * block.expansion

        return nn.Sequential(*layers)
    
    def get_sparsity_loss(self):
        """Global STE budget loss (uniform channels or HLS tile cycle-weighted)."""
        if self.budget_mode == "cycles":
            cost_map = self._hls_tile_costs_by_layer or get_hls_tile_costs_by_layer()
            active_cycles = 0.0
            total_cycles = 0
            for name, module in self.named_modules():
                if isinstance(module, q.PGBinaryConv2d) and module.adaptive_pg:
                    rec = cost_map[name]
                    if module.tile_gates:
                        _, p_tile = module._ste_raw_gates()
                    else:
                        _, gates_ste = module._ste_gates()
                        p_tile = gates_ste.view(rec.num_tiles, module.tile_size).mean(dim=1)
                    active_cycles = active_cycles + (p_tile * float(rec.tile_cost_cycles)).sum()
                    total_cycles += rec.conv_lsb_cycles
            if total_cycles == 0:
                return 0.0
            cycle_frac = active_cycles / float(total_cycles)
            return (cycle_frac - float(self.target_active_cycles)) ** 2

        total_ste = 0.0
        total_channels = 0
        for module in self.modules():
            if isinstance(module, q.PGBinaryConv2d) and module.adaptive_pg:
                _, gates_ste = module._ste_gates()
                total_ste = total_ste + gates_ste.sum()
                total_channels += gates_ste.numel()
        if total_channels == 0:
            return 0.0
        global_frac = total_ste / total_channels
        return (global_frac - self.target_sparsity) ** 2
    
    def get_entropy_loss(self):
        """Global channel-weighted binary entropy loss on tempered gates."""
        total_entropy = 0.0
        total_channels = 0
        for module in self.modules():
            if isinstance(module, q.PGBinaryConv2d) and module.adaptive_pg:
                gates = torch.clamp(module._tempered_gates(), 1e-6, 1.0 - 1e-6)
                entropy = -(gates * torch.log(gates) + (1.0 - gates) * torch.log(1.0 - gates))
                total_entropy = total_entropy + entropy.sum()
                total_channels += gates.numel()
        return total_entropy / total_channels if total_channels > 0 else 0.0
    
    def set_temperature(self, temp):
        """Set temperature for all adaptive PG layers"""
        for module in self.modules():
            if isinstance(module, q.PGBinaryConv2d) and module.adaptive_pg:
                module.set_temperature(temp)
    
    def get_gate_statistics(self):
        """Get gate statistics from all adaptive PG layers"""
        stats = []
        for name, module in self.named_modules():
            if isinstance(module, q.PGBinaryConv2d) and module.adaptive_pg:
                layer_stats = module.get_gate_stats()
                layer_stats['layer_name'] = name
                stats.append(layer_stats)
        return stats

    def forward(self, x):
        x = self.encoder(x)
        out = self.bn1(self.conv1(x))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def resnet20(num_classes=10, batch_size=128, num_gpus=1, adaptive_pg=False, target_sparsity=0.15,
             tile_gates=False, tile_gate_init=None,
             budget_mode="channels", target_active_cycles=None):
    if adaptive_pg:
        print("Adaptive Binary Input PG PreAct RPrelu ResNet-20 BNN (Ada-FracBNN)")
    else:
        print("Binary Input PG PreAct RPrelu ResNet-20 BNN")
    return ResNet(BasicBlock, [3, 3, 3], num_classes=num_classes,
                  batch_size=batch_size, num_gpus=num_gpus, 
                  adaptive_pg=adaptive_pg, target_sparsity=target_sparsity,
                  tile_gates=tile_gates, tile_gate_init=tile_gate_init,
                  budget_mode=budget_mode, target_active_cycles=target_active_cycles)


#########################
# Teacher Model for KD
#########################

class FPBasicBlock(nn.Module):
    """Full precision BasicBlock for teacher model"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(FPBasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class FPResNet(nn.Module):
    """
    Full precision ResNet teacher model for knowledge distillation.
    
    IMPORTANT: This model expects normalized inputs using ImageNet statistics:
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    Input range should be approximately [-2, 2] after normalization.
    """
    def __init__(self, block, num_blocks, num_classes=10):
        super(FPResNet, self).__init__()
        self.in_planes = 16

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def fp_resnet20(num_classes=10):
    """Full precision ResNet-20 teacher model"""
    print("Full Precision ResNet-20 Teacher Model")
    return FPResNet(FPBasicBlock, [3, 3, 3], num_classes=num_classes)


if __name__ == "__main__":
    from thop import profile
    from thop.vision import basic_hooks as hooks
    model = resnet20().cuda()
    input = torch.randn(1, 3, 32, 32)
    output = model(input)

