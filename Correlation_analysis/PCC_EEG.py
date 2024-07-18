##################################

#calculate the Pearson correlation between predicted and actual EEG, denoted as PCC (tps) in the paper

#################################

import os
import argparse
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet
import torch.nn as nn
import matplotlib.pyplot as plt
import torchvision.models as models
from scipy.stats import pearsonr
from collections import defaultdict,OrderedDict
from torch.utils.data import Dataset, DataLoader
import torch
from arch import *

#reproducibiliry
torch.cuda.manual_seed(0)
torch.manual_seed(0)

parser = argparse.ArgumentParser()
parser.add_argument('--sub_idx', default=1, type=int)
parser.add_argument('--categories', default='1654', type=int)  #Image category
parser.add_argument('--regression_out', default='1700', type=int) #EEG size
parser.add_argument('--seed', default= 0, type=int)
parser.add_argument('--modelname', default='resnet50', type=str)
parser.add_argument('--arch', default='resnet', type=str) #ViT or resnet
parser.add_argument('--datatype', default='real', type=str) #human EEG 'real'
parser.add_argument('--archname', default='CNN(concat)_Bk34', type=str)
parser.add_argument('--modelpath', default= '', type=str)

args = parser.parse_args()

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


class EEGResponseDataset(Dataset):

    def __init__(self,sub_idx,arch,datatype,train=True):
        """
        """ 
        imgdata_file = 'img_224_16540/'
        data_file = 'eeg_data/'
        
        if train:
            if arch == 'vit':
                self.ImageData = torch.load(imgdata_file + 'vit_base16_21k_trainingdata.pt')
            else:
                self.ImageData = torch.load(imgdata_file + 'trainingdata.pt')
                
            self.Label = torch.load(data_file +'train_Label.pt')[:]
            
            if datatype == 'real':
                self.EEGResponse = torch.load(data_file +'traineegdata_sub'+str(sub_idx)+'.pt')[:,:,:]
            elif datatype == 'shuffled':
                self.EEGResponse = torch.load(data_file +'shuffled_train_sub'+str(sub_idx)+'.pt')[:,:,:]
            else:
                self.EEGResponse = torch.load(data_file +'random_train_geometric.pt')[:,:,:]
                
            
        else:
            if arch == 'vit':
                self.ImageData = torch.load(imgdata_file +'vit_base16_21k_testingdata.pt')
            else:
                self.ImageData = torch.load(imgdata_file +'testingdata.pt')
                
            self.Label = torch.load(data_file +'test_Label.pt')[:]
            
            if datatype == 'real':
                self.EEGResponse = torch.load(data_file +'testeegdata_sub'+str(sub_idx)+'.pt')[:,:,:]
            elif datatype == 'shuffled':
                self.EEGResponse = torch.load(data_file +'shuffled_test_sub'+str(sub_idx)+'.pt')[:,:,:]
            else:
                self.EEGResponse = torch.load(data_file +'random_test_normal.pt')[:,:,:]
                
            
        print(self.ImageData.size())
        print(self.Label.size())
        print(self.EEGResponse.max(),self.EEGResponse.min())
        
            


    def __len__(self):
        return self.ImageData.size()[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        TheImage = self.ImageData[idx,:,:]
        TheLabel = self.Label[idx]
        TheEEGResponse = self.EEGResponse[idx]
        List_of_Label = [TheEEGResponse,TheLabel]

        return TheImage,List_of_Label[0],List_of_Label[1]
    
class av_pear():
    
    def __init__(self,model_ft,model_path,TestdataLoader,EEG_Testdataset):
        
        self.model_ft = model_ft
        self.model_path = model_path
        self.TestdataLoader = TestdataLoader 
        self.EEG_Testdataset = EEG_Testdataset
    
            
    def load_model(self):
        if os.path.isfile(self.model_path):
            print("=> loading checkpoint '{}'".format(self.model_path))
            checkpoint = torch.load(self.model_path)
        
    
        state_dict = checkpoint['best_model']
        model_dict = self.model_ft.state_dict()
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
        self.model_ft.load_state_dict(model_dict)
        self.model_ft.eval().cuda()                   
    
    def pred_eeg(self):
        self.model_ft.eval()
        self.Predict_EEG =[]
        num_correct = 0
        batch_size = 0
        with torch.no_grad():
            for i_batch, sample_batched in enumerate(self.TestdataLoader):
                local_X = sample_batched[0].cuda()
                local_Y1 = sample_batched[1].cuda()
                local_Y2 = sample_batched[2].cuda()
                yhat_1,yhat_2 = self.model_ft(local_X)
                yhat_1= torch.reshape(yhat_1,[yhat_1.size()[0],17,100])
                batch_size += yhat_1.size()[0]
        
                pred_category,indx_pred = yhat_2.max(1)
                num_correct += (indx_pred == local_Y2).float().sum().item()
                Y = torch.Tensor.cpu(yhat_1)
                self.Predict_EEG.append(Y)
    
            acc = num_correct/batch_size
            print(acc)
            self.Predict_EEG = torch.cat(self.Predict_EEG)
            
    def cal_pearson_coeff(self):
        Bio_EEG = self.EEG_Testdataset.EEGResponse
        Bio_EEG=torch.reshape(Bio_EEG,[1654,17,100])
        
        self.Predict_EEG=torch.reshape(self.Predict_EEG,[1654,17,100])
        
        CorrCoef=np.zeros((Bio_EEG.size()[1],Bio_EEG.size()[2]))
        for c in range(Bio_EEG.size()[1]):
            for t in range(Bio_EEG.size()[2]):
                a=Bio_EEG[:,c,t]
                b=self.Predict_EEG[:,c,t]
                corr, _ =pearsonr(a,b)
                CorrCoef[c,t] = corr

        Avg_Corr = np.mean(CorrCoef,axis=0)
        #Avg_Corr = np.mean(CorrCoef,axis=1)
        
        return Avg_Corr

path_dir = 'multi_seeds/' + args.archname + '_seed=' + str(args.seed)
COR = []
for i in range(10):   #10 subjects
    args.sub_idx = i
    real_model_path = path_dir + '/' + 'real_zeeg_sub' + str(args.sub_idx) + '_' + args.modelname + '.pth'
    print(real_model_path)
    EEG_Testdataset = EEGResponseDataset(sub_idx=i,arch=args.arch,datatype=args.datatype,train=False)
    TestdataLoader = DataLoader(EEG_Testdataset, batch_size=64,shuffle=False, num_workers=4)
    A = av_pear(model_ft,real_model_path,TestdataLoader,EEG_Testdataset)
    A.load_model()
    A.pred_eeg()
    Avg_Corr = A.cal_pearson_coeff()
    COR.append(Avg_Corr)
    
dataname = path_dir + '/' + 'pearson_coeff_channel.npy'
print(dataname)
np.save(dataname, np.array(COR))
