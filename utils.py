import cv2
import numpy as np
from args import args_parser
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import os

args = args_parser()
device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

class AverageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def accuracy(outputs, targets):
    batch_size = targets.size(0)
    _, pred = outputs.topk(1, 1, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1))
    n_correct_elems = correct.float().sum().item()
    return n_correct_elems / batch_size

def visualize_images(imgs, x_salient, x_context, attn_maps, epoch, filename, save_path=None):

    if save_path:
        os.makedirs(save_path, exist_ok=True)

    unnormalize = transforms.Compose([
        transforms.Normalize(mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                             std=[1/0.229, 1/0.224, 1/0.225])
    ])

    imgs = unnormalize(imgs.cpu())
    x_salient = unnormalize(x_salient.cpu())
    x_context = unnormalize(x_context.cpu())

    imgs = imgs.permute(0, 2, 3, 1).numpy()
    x_salient = x_salient.permute(0, 2, 3, 1).numpy()
    x_context = x_context.permute(0, 2, 3, 1).numpy()

    attn_maps = attn_maps.cpu().numpy()

    img = imgs[0]
    sal = x_salient[0]
    ctx = x_context[0]
    heatmap = attn_maps[0]

    if heatmap.ndim == 3:  # (1, H, W) -> (H, W)
        heatmap = heatmap.squeeze(0)

    def save_single_plot(image, title, suffix, cmap=None, overlay=None, alpha=0.4):
        fig, ax = plt.subplots(figsize=(6, 6))

        if overlay is None:
            ax.imshow(image, cmap=cmap)
        else:
            ax.imshow(image)
            ax.imshow(overlay, cmap=cmap, alpha=alpha)

        ax.set_title(title)
        ax.axis("off")
        plt.tight_layout()

        if save_path:
            plt.savefig(os.path.join(save_path, f"{filename}_{suffix}_epoch{epoch}.png"))

        plt.close()

    save_single_plot(img, f"Original (Epoch {epoch})", "original")
    save_single_plot(sal, f"Salient (Epoch {epoch})", "salient")
    save_single_plot(ctx, f"Context (Epoch {epoch})", "context")
    save_single_plot(heatmap, f"Heatmap (Epoch {epoch})", "heatmap", cmap="jet")
    save_single_plot(img, f"Overlay (Epoch {epoch})", "overlay", cmap="jet", overlay=heatmap, alpha=0.4)