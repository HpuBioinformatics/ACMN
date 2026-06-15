import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import AverageMeter, accuracy 
from args import args_parser
from torch.cuda.amp import autocast, GradScaler

args = args_parser()
device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

def KD_loss(outputs, targets):
    log_softmax_out = F.log_softmax(outputs / args.temperature, dim=1)
    softmax_target = F.softmax(targets / args.temperature, dim=1)
    kd_loss = nn.KLDivLoss(reduction='batchmean')(log_softmax_out, softmax_target) * (args.temperature ** 2)
    return kd_loss

def train(epoch, train_loader, ts_net, optim_1, criterion, loss_coefficient):
    print('train at epoch {}'.format(epoch))

    ts_net.train()
    losses = AverageMeter()
    accuracies_1 = AverageMeter()
    accuracies_2 = AverageMeter()
    accuracies_3 = AverageMeter()
    accuracies_4 = AverageMeter()
    accuracies_5 = AverageMeter()

    scaler = GradScaler()

    for i, (filenames, imgs, labels) in enumerate(train_loader):

        imgs = imgs.to(device)
        labels = labels.to(device)

        optim_1.zero_grad()

        with autocast():
            logits, logits_integration, gates = ts_net(imgs)
            Teacher_logits = logits[3].detach()

            loss = 0.0
            
            for logit in logits:
                loss += criterion(logit, labels)

            loss += KD_loss(logits[0], Teacher_logits) * loss_coefficient
            loss += KD_loss(logits[1], Teacher_logits) * loss_coefficient
            loss += KD_loss(logits[2], Teacher_logits) * loss_coefficient

        scaler.scale(loss).backward()
        scaler.step(optim_1)
        scaler.update()

        loss_val = loss.item()
        batch_size = imgs.size(0)
        losses.update(loss_val, batch_size)
        
        with torch.no_grad():
            acc1 = accuracy(logits[0].detach(), labels)
            acc2 = accuracy(logits[1].detach(), labels)
            acc3 = accuracy(logits[2].detach(), labels)
            acc4 = accuracy(logits[3].detach(), labels)
            acc_integration = accuracy(logits_integration.detach(), labels)

        accuracies_1.update(acc1, batch_size)
        accuracies_2.update(acc2, batch_size)
        accuracies_3.update(acc3, batch_size)
        accuracies_4.update(acc4, batch_size)
        accuracies_5.update(acc_integration, batch_size)

        if (i % 50 == 0 and i != 0) or i + 1 == len(train_loader):
            current_lr = optim_1.param_groups[0]['lr']

            print('Train: Epoch[{}]:{}/{} Learning Rate: {:.6f} Loss:{:.4f} Acc1:{:.2f}% Acc2:{:.2f}% Acc3:{:.2f}% Acc4:{:.2f}% Acc_Integration:{:.2f}%'.format(
                epoch, i, len(train_loader), current_lr, 
                losses.avg,
                accuracies_1.avg * 100,
                accuracies_2.avg * 100,
                accuracies_3.avg * 100,
                accuracies_4.avg * 100,
                accuracies_5.avg * 100
                ))

    return accuracies_5.avg