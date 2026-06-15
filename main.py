import os #通过系统查看目录文件路径
import torch
import torch.nn as nn
from args import args_parser
from train import train
from val import validation
from datasets import load_datasets
from collections import OrderedDict
from models.model import *
from time import time
import numpy as np
import torch

args = args_parser()
best_acc = [0, 0, 0, 0, 0, 0, 0]
best_epoch = [0, 0, 0, 0, 0, 0, 0]

learning_rate = 0.0002
min_lr = 1e-6

if __name__ == '__main__':

    # load device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # load datasets feat
    train_list = args.train_list.replace('dataset', args.dataset)
    val_list = args.val_list.replace('dataset', args.dataset)
   
    train_loader, val_loader = load_datasets(args.data_dir, 
                                             train_list, 
                                             val_list, 
                                             args.batch_size, 
                                             args.img_size, 
                                             args.n_workers)

    # bulid model
    resume_path = args.resume_path.replace('dataset', args.dataset)  \
                                  .replace('trainratio',args.trainratio)  \
                                  .replace('main', args.arch_main)   \
                                  .replace('salient', args.arch_salient)   \
                                  .replace('context', args.arch_context) \
                                  .replace('times', args.times) 
   
    if args.dataset=='AID':
        n_classes = 30
    elif args.dataset=='UCMerced_LandUse':
        n_classes = 21
    elif args.dataset=='NWPU-RESISC45':
        n_classes = 45
    elif args.dataset=='RSSCN7':
        n_classes = 7

    ts_net = ThreeStreamClassifier(arch_main=args.arch_main, arch_salient=args.arch_salient, arch_context=args.arch_context, n_classes=n_classes).to(device)


    
    if not os.path.exists('checkpoints'):
        os.mkdir('checkpoints')    

    # criterion and optimizer
    criterion = nn.CrossEntropyLoss().to(device)
    params_main, params_salient, params_context, fusion_params = ts_net.get_parameters()

    optim_1 = torch.optim.Adam(
        [
            {'params': params_main, 'lr': learning_rate},
            {'params': params_salient, 'lr': learning_rate},
            {'params': params_context, 'lr': learning_rate},
            {'params': fusion_params, 'lr': learning_rate} 
        ],
        weight_decay=1e-4
    )

    sche_1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim_1,
        T_max=40,
        eta_min=min_lr
    )

    # train model
    train_time = 0
    val_time = 0
    all_time = 0
    for i in range(args.start_epoch, args.epochs):

        beg_time = time()
        train_acc = train(i, train_loader, ts_net, optim_1,  criterion, args.loss_coefficient)
        end_time = time()
        train_time = train_time + (end_time - beg_time)
        all_time = all_time + (end_time - beg_time)
        print ('training_time: ', train_time)

        beg_time = time()
        best_acc, val_acc = validation(i, best_acc, best_epoch, val_loader, ts_net, optim_1, resume_path, criterion, args.loss_coefficient)
        end_time = time()
        val_time = val_time + (end_time - beg_time)
        all_time = all_time + (end_time - beg_time)
        print ('validation_time: ', val_time)
        print ('all_time: ', all_time)
        print ('')	

        sche_1.step()