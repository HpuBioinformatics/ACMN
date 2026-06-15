import argparse

def args_parser():
	parser = argparse.ArgumentParser(description='Build the splits of remote datasets')
	
	# root setting
	parser.add_argument('--device', type=str, default='cuda:1', help="Device to use for computation (e.g., 'cuda:0', 'cuda:1', or 'cpu')")
	parser.add_argument('--data_dir', default='./datasets', type=str)
	parser.add_argument('--dataset', default='NWPU-RESISC45', type=str, choices=['AID', 'UCMerced_LandUse', 'NWPU-RESISC45', 'RSSCN7'])
	parser.add_argument('--class_list', default='dataset/splits/classInd.txt', type=str)
	parser.add_argument('--train_list', default='dataset/splits/train_split.txt', type=str)
	parser.add_argument('--val_list', default='dataset/splits/val_split.txt', type=str)
	parser.add_argument('--trainratio', default='0.5', type=str, choices=['0.1', '0.2', '0.5', '0.8'])
	parser.add_argument('--times', default='1', type=str, choices=['1', '2', '3', '4','5'])
	parser.add_argument('--resume_path', default='checkpoints/dataset_trainratio_main_salient_context_times.pth', type=str)

	# model setting
	parser.add_argument('--arch_main', default='efficientnet_b3', type=str, choices=['resnet18', 'resnet34', 'resnet50', 'efficientnet_b3'])
	parser.add_argument('--arch_salient', default='efficientnet_b3', type=str, choices=['resnet18', 'resnet34', 'resnet50', 'efficientnet_b3'])
	parser.add_argument('--arch_context', default='efficientnet_b3', type=str, choices=['resnet18', 'resnet34', 'resnet50', 'efficientnet_b3'])
	parser.add_argument('--batch_size', default=24, type=int)
	parser.add_argument('--img_size', default=256, type=int)
	parser.add_argument('--n_workers', default=8, type=int)
	

	# train setting
	parser.add_argument('--start_epoch', default=0, type=int)
	parser.add_argument('--epochs', default=50, type=int)
	parser.add_argument('--step_size', default=20, type=int)
	parser.add_argument('--lr', default=1e-4, type=float)	

	# kd setting
	parser.add_argument('--temperature', default=3.0, type=float)
	parser.add_argument('--loss_coefficient', default=1.0, type=float)
	args = parser.parse_args()
	return args