import torch
import torch.nn as nn
import torch.nn.functional as F
from . import *
from torchvision import models
import torchvision.transforms as T
from args import args_parser
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from torchvision.models import resnet18, resnet34, resnet50
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights

args = args_parser()

def get_backbone(arch):
    
    if arch == 'resnet18':
        model = ResNet18(pretrained=True)
        out_dim = 512
    elif arch == 'resnet34':
        model = ResNet34(pretrained=True)
        out_dim = 512
    elif arch == 'resnet50':
        model = ResNet50(pretrained=True)
        out_dim = 2048

    elif arch == 'efficientnet_b3':
        model = EfficientNet(pretrained=True)
        out_dim = 1536

    return model, out_dim 


class ResNet18(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        self.stage1 = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool
        )
        self.stage2 = net.layer1
        self.stage3 = net.layer2
        self.stage4 = net.layer3
        self.stage5 = net.layer4

    def get_features(self, x):
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        x5 = self.stage5(x4)
        return [x1, x2, x3, x4, x5]

    def forward(self, x):
        feats = self.get_features(x)
        return feats[-1]  


class ResNet34(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet34(weights=weights)

        self.stage1 = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool
        )
        self.stage2 = net.layer1
        self.stage3 = net.layer2
        self.stage4 = net.layer3
        self.stage5 = net.layer4

    def get_features(self, x):
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        x5 = self.stage5(x4)
        return [x1, x2, x3, x4, x5]

    def forward(self, x):
        feats = self.get_features(x)
        return feats[-1]


class ResNet50(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet50(weights=weights)

        self.stage1 = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool
        )
        self.stage2 = net.layer1
        self.stage3 = net.layer2
        self.stage4 = net.layer3
        self.stage5 = net.layer4

    def get_features(self, x):
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        x5 = self.stage5(x4)
        return [x1, x2, x3, x4, x5]

    def forward(self, x):
        feats = self.get_features(x)
        return feats[-1]


class EfficientNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        efficientnet = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features_1 = efficientnet.features[0:3]
        self.features_2 = efficientnet.features[3]
        self.features_3 = efficientnet.features[4:]


    def get_features(self, x):
        
        x1 = self.features_1(x)
        x2 = self.features_2(x1)
        x3 = self.features_3(x2)
        
        return [x1,x2,x3]

    def forward(self, x):
        feats = self.get_features(x)
        return feats[-1]


class DualPathGatedFusion(nn.Module):#Channel-Spatial Adaptive Fusion

    def __init__(self, c_main, c_salient, c_context, out_channels=512):
        super().__init__()
        # 1. 
        self.proj_m = nn.Conv2d(c_main, out_channels, 1)
        self.proj_s = nn.Conv2d(c_salient, out_channels, 1)
        self.proj_c = nn.Conv2d(c_context, out_channels, 1)

        # 2. 
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels * 3, out_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, 3, 1),
            nn.Softmax(dim=1) # 
        )

        # 3. 
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(out_channels * 3, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

        self.fuse_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, fm, fs, fc):

        fm = self.proj_m(fm)
        fs = self.proj_s(fs)
        fc = self.proj_c(fc)

        cat_feat = torch.cat([fm, fs, fc], dim=1)

        c_weights = self.channel_gate(cat_feat)
        
        fused = c_weights[:, 0:1] * fm + c_weights[:, 1:2] * fs + c_weights[:, 2:3] * fc

        s_mask = self.spatial_gate(cat_feat)
        fused = fused * s_mask + fm  

        return self.fuse_conv(fused), c_weights


class ThreeStreamClassifier(nn.Module):
    def __init__(self, arch_main='resnet50', arch_salient='resnet18', arch_context='resnet18', n_classes=30):
        super(ThreeStreamClassifier, self).__init__()

        self.pooling = nn.AdaptiveAvgPool2d(1)

        # Main stream
        self.base_main, self.feature_dim_main = get_backbone(arch_main)
        self.fc_main = nn.Linear(self.feature_dim_main, n_classes)

        # Salient stream
        self.base_salient, self.feature_dim_salient = get_backbone(arch_salient)
        self.fc_salient = nn.Linear(self.feature_dim_salient, n_classes)

        # Context stream
        self.base_context, self.feature_dim_context = get_backbone(arch_context)
        self.fc_context = nn.Linear(self.feature_dim_context, n_classes)

        self.fusion_layer = DualPathGatedFusion(
            self.feature_dim_main, 
            self.feature_dim_salient, 
            self.feature_dim_context,
            out_channels=512
        )

        self.fc_fusion = nn.Linear(512, n_classes)

    def generate_attention_map(self, feat_map):
        # [B, C, H, W] -> [B, 1, H, W]
        attn = feat_map.mean(dim=1, keepdim=True)

        # Min-Max [0, 1]
        attn_min = attn.amin(dim=(2, 3), keepdim=True)
        attn_max = attn.amax(dim=(2, 3), keepdim=True)
        attn = (attn - attn_min) / (attn_max - attn_min + 1e-6)

        attn = F.interpolate(attn, size=(args.img_size, args.img_size), mode='bilinear', align_corners=False)

        return attn

    def apply_mask(self, img, attn_map, mode='salient'):#spatial_masking
        if mode == 'salient':
            out = img * attn_map
        elif mode == 'context':
            out = img * ((1 - attn_map) * 0.5)
        else:
            raise ValueError(f"Unknown mask mode: {mode}")
        return out

    def get_parameters(self):
        params_main = list(self.base_main.parameters()) + list(self.fc_main.parameters())
        params_salient = list(self.base_salient.parameters()) + list(self.fc_salient.parameters())
        params_context = list(self.base_context.parameters()) + list(self.fc_context.parameters())
        fusion_params = list(self.fc_fusion.parameters()) + list(self.fusion_layer.parameters())
        return params_main, params_salient, params_context, fusion_params

    def forward(self, x):
        img_b = x.size(0)
        # Main stream
        feat_map_main = self.base_main.get_features(x)
        feat_main = self.pooling(feat_map_main[-1]).view(img_b, -1)
        logits_main = self.fc_main(feat_main)

        # attention map
        with torch.no_grad():
            attn_map = self.generate_attention_map(feat_map_main[-1])
            x_salient = self.apply_mask(x, attn_map, mode='salient')
            x_context = self.apply_mask(x, attn_map, mode='context')

        # Salient stream
        feat_map_salient = self.base_salient.get_features(x_salient)
        feat_salient = self.pooling(feat_map_salient[-1]).view(img_b, -1)
        logits_salient = self.fc_salient(feat_salient)

        # Context stream
        feat_map_context = self.base_context.get_features(x_context)
        feat_context = self.pooling(feat_map_context[-1]).view(img_b, -1)
        logits_context = self.fc_context(feat_context)

        # CSAF
        f_fused_map, gates = self.fusion_layer(feat_map_main[-1], feat_map_salient[-1], feat_map_context[-1])
        # Fushion Classifier
        f_fused_vec = self.pooling(f_fused_map).view(img_b, -1)
        logits_fused = self.fc_fusion(f_fused_vec)  

        logits = [logits_main, logits_salient, logits_context, logits_fused]

        gates = 0

        with torch.no_grad():
            logits_integration = (logits[0] + logits[1] + logits[2] + logits[3])/4

        return logits, logits_integration, gates