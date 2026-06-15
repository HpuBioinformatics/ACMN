# Requirements
Pytorch 1.7, python 3.8, CUDA 11.0 

# Usage
Dataset would be arranged as the following form (taking AID as an example):
```
./datasets/AID/
│
├── images/                  
│   ├── agricultural
│   ├── airplane
│   ├── baseballdiamond
│   └── ...
└── splits-0.5
```


Build the training and validation list (Taking AID as an example):
> cd ./datasets  
> python build_list.py  --data_dir ./datasets/AID/images  --out_dir ./AID/splits-0.5  --train_ratio 0.5

Train the model(validate the model every epoch):  
> cd ..  
> python main.py  --device cuda:0  --dataset AID  --class_list dataset/splits-0.5/classInd.txt  --train_list dataset/splits-0.5/train_split.txt  --val_list dataset/splits-0.5/val_split.txt  --trainratio 0.5  --arch_main efficientnet_b3  --arch_salient efficientnet_b3  --arch_context efficientnet_b3  --times 1