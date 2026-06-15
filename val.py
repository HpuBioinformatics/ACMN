import torch
import torch.nn as nn
from utils import *
from pycm import *
from args import args_parser
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as T
from pathlib import Path
from PIL import Image

args = args_parser()
device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

def validation(epoch, best_acc, best_epoch, val_loader, ts_net, optim_1, resume_path, criterion, loss_coefficient):
    print('val at epoch {}'.format(epoch))

    ts_net.eval()
    losses = AverageMeter()
    accuracies_1 = AverageMeter()
    accuracies_2 = AverageMeter()
    accuracies_3 = AverageMeter()
    accuracies_4 = AverageMeter()
    accuracies_5 = AverageMeter()


    with torch.no_grad():
        for i, (filenames, imgs, labels) in enumerate(val_loader):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits, logits_integration, gates = ts_net(imgs)

            loss = 0.0
            for logit in logits:
                loss += criterion(logit, labels)

            loss_val = loss.item()
            batch_size = imgs.size(0)
            losses.update(loss_val, batch_size)

            acc1 = accuracy(logits[0], labels)
            acc2 = accuracy(logits[1], labels)
            acc3 = accuracy(logits[2], labels)
            acc4 = accuracy(logits[3], labels)
            acc_integration = accuracy(logits_integration, labels)

            accuracies_1.update(acc1, batch_size)
            accuracies_2.update(acc2, batch_size)
            accuracies_3.update(acc3, batch_size)
            accuracies_4.update(acc4, batch_size)
            accuracies_5.update(acc_integration, batch_size)

            if (i % 50 == 0 and i != 0) or i + 1 == len(val_loader):
                print('Validation: Epoch[{}]:{}/{} Loss:{:.4f} Acc1:{:.2f}% Acc2:{:.2f}% Acc3:{:.2f}% Acc4:{:.2f}% Acc_Integration:{:.2f}%'.format(
                    epoch, i, len(val_loader), losses.avg,
                    accuracies_1.avg * 100,
                    accuracies_2.avg * 100,
                    accuracies_3.avg * 100,
                    accuracies_4.avg * 100,
                    accuracies_5.avg * 100
                    ))

    if accuracies_1.avg >= best_acc[0]:
        best_acc[0] = accuracies_1.avg
        best_epoch[0] = epoch
    if accuracies_2.avg >= best_acc[1]:
        best_acc[1] = accuracies_2.avg
        best_epoch[1] = epoch
    if accuracies_3.avg >= best_acc[2]:
        best_acc[2] = accuracies_3.avg
        best_epoch[2] = epoch
    if accuracies_4.avg >= best_acc[3]:
        best_acc[3] = accuracies_4.avg
        best_epoch[3] = epoch

    if accuracies_5.avg >= best_acc[4]:
        best_acc[4] = accuracies_5.avg
        best_epoch[4] = epoch
        save_file_path = resume_path
        states = {
            'state_dict': ts_net.state_dict(),
            'epoch': epoch,
            'optim_1': optim_1.state_dict(),
            'acc': best_acc[4]
        }
        torch.save(states, save_file_path)
        print('Saved best model!')

    print('curr_acc5: {:.2f}%'.format(accuracies_5.avg * 100))
    print('best_acc5: {:.2f}%,best_epoch:{}'.format(best_acc[4] * 100, best_epoch[4]))
    print('best_acc1: {:.2f}%,best_epoch:{}'.format(best_acc[0] * 100, best_epoch[0]))
    print('best_acc2: {:.2f}%,best_epoch:{}'.format(best_acc[1] * 100, best_epoch[1]))
    print('best_acc3: {:.2f}%,best_epoch:{}'.format(best_acc[2] * 100, best_epoch[2]))
    print('best_acc4: {:.2f}%,best_epoch:{}'.format(best_acc[3] * 100, best_epoch[3]))

    return best_acc, accuracies_5.avg