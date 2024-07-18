import torch
import os
import numpy as np
import torchvision.models as models
from collections import OrderedDict
from torchvision.models import resnet
import eagerpy as ep
import foolbox as fb
from arch_robustness import *
import argparse
from torch.utils.data import Dataset, DataLoader


#reproducibiliry
torch.cuda.manual_seed(0)
torch.manual_seed(0)
print(torch.cuda.is_available())

parser = argparse.ArgumentParser()
parser.add_argument('--sub_idx', default=1, type=int)
parser.add_argument('--categories', default='1654', type=int)
parser.add_argument('--regression_out', default='1700', type=int) #EEG shape 
parser.add_argument('--modelname', default='resnet50', type=str)
parser.add_argument('--archname', default='CNN(concat)_Bk34', type=str)
parser.add_argument('--seed', default= 17, type=int)
parser.add_argument('--arch', default='resnet', type=str)   #Vision Transformer or resnet
parser.add_argument('--pthname', default='', type=str)
parser.add_argument('--modelpath', default= '', type=str)
parser.add_argument('--attacktype', default= 'L2PGD', type=str)

args = parser.parse_args()

path_dir = 'multi_seeds/' + args.archname + '_seed=' + str(args.seed)+ args.pthname + '/'


baseline_model_path = path_dir + 'baseline_' + args.modelname + '_all.pth'
real_model_path = path_dir + 'real_zeeg_sub' + str(args.sub_idx) + '_' + args.modelname + args.pthname + '.pth'
shuffled_model_path = path_dir + 'shuffled_zeeg_sub' + str(args.sub_idx) + '_' + args.modelname + args.pthname + '.pth'
random_model_path = path_dir + 'random' + '_' + args.modelname + args.pthname + '.pth'
random_normal_model_path = path_dir + 'random_normal' + '_' + args.modelname + args.pthname + '.pth'

args.modelpath = [baseline_model_path,real_model_path,shuffled_model_path,random_model_path,random_normal_model_path]
print(args.modelpath)
    
class EEGResponseDataset(Dataset):

    def __init__(self,arch,train=True):
        """
        """ 
        
        imgdata_file = 'img_224_16540/'
        
        
        if train:
            
            if arch == 'vit':
                self.ImageData = torch.load(imgdata_file + 'vit_base16_21k_trainingdata.pt')
            else:
                self.ImageData = torch.load(imgdata_file + 'trainingdata.pt')
            
            self.Label = torch.load(imgdata_file +'train_Label.pt')
            
        else:
            if arch == 'vit':
                self.ImageData = torch.load(imgdata_file +'vit_base16_21k_testingdata.pt')
            else:
                self.ImageData = torch.load(imgdata_file +'testingdata.pt')
                
            self.Label = torch.load(imgdata_file +'test_Label.pt')  
            
        print(self.ImageData.size()[0])
        print(self.Label.size())
        
            


    def __len__(self):
        return self.ImageData.size()[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        TheImage = self.ImageData[idx,:,:]
        TheLabel = self.Label[idx]   

        return TheImage,TheLabel
    
#EEG_Traindataset = EEGResponseDataset(arch = args.arch,train=True)
EEG_Testdataset = EEGResponseDataset(arch = args.arch,train=False)

#TraindataLoader = DataLoader(EEG_Traindataset, batch_size=64,shuffle=True, num_workers=4)
TestdataLoader = DataLoader(EEG_Testdataset, batch_size=60,shuffle=False, num_workers=4)
del EEG_Testdataset

if args.attack == 'L2PGD':
    attack = fb.attacks.L2PGD()
    epsilons = [
        0.001,
        0.005,
        0.007,
        0.01,
        0.02,
        0.03,
        0.05,
        0.07,
        0.1,
        0.2,
        0.3,
        0.5,
        0.7,
        1.0,
      ] 
elif args.attack == 'LinfPGD':
    attack = fb.attacks.LinfPGD()
    epsilons = [
        0.0,
        0.00001,
        0.00002,
        0.00003,
        0.00004,
        0.00005,
        0.00006,
        0.00007,
        0.00008,
        0.0001,
        0.0003,
        0.0005,
        0.0007,
        0.0008,
        0.001,
        0.008,
        0.01,
        0.1,
    ]
elif args.attack == 'L2Carlini':
    attack = fb.attacks.L2CarliniWagnerAttack(steps=1000)
    epsilons = [
        0.0,
        0.00001,
        0.00003,
        0.00005,
        0.00007,
        0.00008,
        0.0001,
        0.0003,
        0.0005,
        0.0007,
        0.0008,
        0.001,
        0.008,
        0.01,
        0.1,
        0.3,
    ]



def run_attack(TestdataLoader, fmodel, epsilons):
    num_correct = 0
    batch_size = 0

    # Mixed precision settings
    scaler = torch.cuda.amp.GradScaler()

    for i_batch, sample_batched in enumerate(TestdataLoader):
        images = sample_batched[0].cuda()
        labels = sample_batched[1].cuda()

        images = ep.astensor(images)
        labels = ep.astensor(labels)

        # Clear cache to free up memory
        torch.cuda.empty_cache()

        # Use mixed precision
        with torch.cuda.amp.autocast():
            criterion = fb.criteria.Misclassification(labels)
            raw_advs, clipped_advs, success = attack(fmodel, images, criterion, epsilons=epsilons)
        
        # Ensure memory is freed after the attack
        del images, labels
        
        # Sync CUDA to ensure the operation is completed
        torch.cuda.synchronize()

        num_correct += success.float32().sum(axis=-1)
        print(success)
        batch_size += raw_advs[0].shape[0]

        # Clear cache again
        torch.cuda.empty_cache()

    robust_accuracy = 1 - num_correct / batch_size

    return robust_accuracy


def get_fmodel(arch,model,modelpath):
    
    if os.path.isfile(modelpath):
        print("=> loading checkpoint '{}'".format(modelpath))
        checkpoint = torch.load(modelpath)
        
    if model == single_model:
        print('single')
        model.load_state_dict(checkpoint['best_model'])
        
    else:
        print('multi')
        state_dict = checkpoint['best_model']
        model_dict = model.state_dict()
        new_state_dict = OrderedDict()
        matched_layers, discarded_layers = [], []

        for k, v in state_dict.items():
            if k.startswith('module.'):
                k = k[7:] # discard module.

            if k in model_dict and model_dict[k].size() == v.size():
                new_state_dict[k] = v
                matched_layers.append(k)
        else:
            discarded_layers.append(k)

        model_dict.update(new_state_dict)
        model.load_state_dict(model_dict)
        
    model = torch.nn.DataParallel(model)
    model = model.eval()
    
    if arch == 'vit':
        bounds = (-1,1)
    else:
        bounds = (-3, 3)

    fmodel = fb.PyTorchModel(model, bounds=bounds)
    fmodel = fmodel.transform_bounds((-3, 3))
    
    return fmodel

baseline_model = models.__dict__[args.modelname](pretrained=False)
num_ftrs=baseline_model.fc.in_features
baseline_model.fc = torch.nn.Linear(num_ftrs, args.categories,bias = True)
    
if args.archname == 'CNN_Bk4':  #CNN_Bk4 in the Table of the article
    model_ft = multi_output_model(args.modelname,categories=1654,regression_out=1700,frozen_layer=False)
elif args.archname == 'CNN(concat)_Bk1234':
    model_ft = CustomResNet_1(modelname=args.modelname)  
elif args.archname == 'CNN(concat)_Bk34':
    model_ft = CustomResNet_2(modelname=args.modelname)
elif args.archname == 'CNN(concat)_Bk12':
    model_ft = CustomResNet_3(modelname=args.modelname)
elif args.archname == 'CNN(avg)_Bk34':
    model_ft = CustomResNet_4(modelname=args.modelname)
elif args.archname == 'RNN(LSTM)_Bk2':
    model_ft = CustomResNet_5(modelname=args.modelname)
elif args.archname == 'RNN_Bk4':
    model_ft = CustomResNet_6(modelname=args.modelname,times=1)
elif args.archname == 'RNN_Bk2 ':
    model_ft = RensetRNN_1(times=4,out_features=1700)
elif args.archname == 'Trans_Bk4':
    model_ft = CustomResNet_7(modelname=args.modelname,emb_size=256,nhead=32,dropout=0.5,num_layer=6)
elif args.archname == 'CNN(avg)_Bk1234':
    model_ft = CustomResNet_8(modelname=args.modelname)
elif args.archname == 'RNN_Bk3 ':
    model_ft = RensetRNN_2(times=4,out_features=1700)
elif args.archname == 'RNN(LSTM)_Bk1':
    model_ft = CustomResNet_9(modelname=args.modelname)
elif args.archname == 'CNN(concat)_Bk234':
    model_ft = CustomResNet_10(modelname=args.modelname)
elif args.archname == 'CNN(avg)_Bk234':
    model_ft = CustomResNet_11(modelname=args.modelname)
elif args.archname == 'RNN(concat)_Bk34':
    model_ft = CustomResNet_12(modelname=args.modelname,times=1)
elif args.archname == 'RNN(avg)_Bk34':
    model_ft = CustomResNet_13(modelname=args.modelname,times=1)
elif args.archname == 'Trans_Bk2':
    model_ft = CustomResNet_14(modelname=args.modelname,emb_size=256,nhead=32,dropout=0.5,num_layer=6)
elif args.archname == 'Trans_Bk1':
    model_ft = CustomResNet_15(modelname=args.modelname,emb_size=256,nhead=32,dropout=0.5,num_layer=6) 
elif args.archname == 'Att(concat)_Bk34':
    model_ft = CustomResNet_16(modelname=args.modelname)
elif args.archname == 'Att_Bk4':
    model_ft = CustomResNet_17(modelname=args.modelname)
elif args.archname == 'Att_Bk3':
    model_ft = CustomResNet_18(modelname=args.modelname)
elif args.archname == 'Att_Bk2':
    model_ft = CustomResNet_19(modelname=args.modelname)
elif args.archname == 'Trans_Bk3':
    model_ft = CustomResNet_20(modelname=args.modelname,emb_size=256,nhead=32,dropout=0.5,num_layer=6)
elif args.archname == 'Att(concat)_Bk12':
    model_ft = CustomResNet_21(modelname=args.modelname)

torch.cuda.empty_cache()

fmodel_baseline = get_fmodel(args.arch,baseline_model,args.modelpath[0])
rob_acc_baseline = run_attack(TestdataLoader,fmodel_baseline,epsilons).numpy()
del fmodel_baseline


fmodel_multi_real = get_fmodel(args.arch,model_ft,args.modelpath[1])
rob_acc_multi_real = run_attack(TestdataLoader,fmodel_multi_real,epsilons).numpy()
del fmodel_multi_real


fmodel_multi_shuffled = get_fmodel(args.arch,model_ft,args.modelpath[2])
rob_acc_multi_shuffled = run_attack(TestdataLoader,fmodel_multi_shuffled,epsilons).numpy()
del fmodel_multi_shuffled



fmodel_multi_random = get_fmodel(args.arch,model_ft,args.modelpath[3])
rob_acc_multi_random = run_attack(TestdataLoader,fmodel_multi_random,epsilons).numpy()
del fmodel_multi_random


fmodel_multi_random_normal = get_fmodel(args.arch,model_ft,args.modelpath[4])
rob_acc_multi_random_normal = run_attack(TestdataLoader,fmodel_multi_random_normal,epsilons).numpy()
del fmodel_multi_random_normal


save_dir = path_dir 

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    
filename = save_dir + args.attacktype + '_robust_acc_sub' + str(args.sub_idx) + '.npy'
print(filename)

# save model
np.save(filename, {
            'rob_baseline': rob_acc_baseline,
            'rob_multi_real': rob_acc_multi_real,
            'rob_multi_shuffled': rob_acc_multi_shuffled,
            'rob_multi_random': rob_acc_multi_random,
            'rob_multi_random_normal': rob_acc_multi_random_normal,
            })

