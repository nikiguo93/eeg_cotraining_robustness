from __future__ import print_function, division
import os
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from AutomaticWeightedLoss import AutomaticWeightedLoss
from torchvision import transforms, utils
from torch.nn import MSELoss as MSELoss, CrossEntropyLoss
from torch.optim import Adam as Adam
from arch import *
from copy import deepcopy
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--sub_idx', default=1, type=int)
parser.add_argument('--datatype', default='real', type=str)
parser.add_argument('--modelname', default='resnet50', type=str)
parser.add_argument('--archname', default='CNN_Bk4', type=str)
parser.add_argument('--seed', default= 337, type=int)
parser.add_argument('--lr', default= 5e-6, type=float)
parser.add_argument('--is_to_savefile', default= True, type=str)
parser.add_argument('--arch', default='resnet', type=str)
parser.add_argument('--writerpath', default= 'writerpath/', type=str)

args = parser.parse_args()

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

#reproducibiliry
print(args.seed)
torch.cuda.manual_seed(args.seed)
torch.manual_seed(args.seed)

#cuda
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print(torch.cuda.device_count())

sub_idx = args.sub_idx
datatype =  args.datatype
print(datatype)

results_dir = 'multi_seeds/' + args.archname + '_seed=' + str(args.seed)
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

# Writer will output to ./runs/ directory by default
writerpath= args.writerpath

if datatype == 'real':
    writer = SummaryWriter(writerpath+'runs/mtl_resnet50_sub'+str(sub_idx)+ '_seed=' + str(args.seed) + '_' + args.archname + '_' + args.datatype)
elif datatype == 'shuffled':
    writer = SummaryWriter(writerpath+'runs/mtl_resnet50_sub'+str(sub_idx)+'_seed=' + str(args.seed) +'_' + args.archname + '_' + args.datatype)
else:
    writer = SummaryWriter(writerpath+'runs/mtl_resnet50_sub'+str(sub_idx)+'_seed=' + str(args.seed) +'_' + args.archname + '_' + args.datatype)


plt.ion()   # interactive mode


class EEGResponseDataset(Dataset):

    def __init__(self,sub_idx,arch,datatype,train=True):
        """
        """ 
        imgdata_file = 'img_224_16540/'
        data_file = 'eeg_data/'
        
        if train:
            
            self.ImageData = torch.load(imgdata_file + 'trainingdata.pt')
                
            self.Label = torch.load(imgdata_file +'train_Label.pt')[:]
            
            if datatype == 'real':
                self.EEGResponse = torch.load(data_file +'traineegdata_sub'+str(sub_idx)+'.pt')[:,:,:]
            elif datatype == 'shuffled':
                self.EEGResponse = torch.load(data_file +'shuffled_train_sub'+str(sub_idx)+'.pt')[:,:,:]
            else:
                self.EEGResponse = torch.load(data_file +'random_train_geometric.pt')[:,:,:]
                
                
            
        else:
            self.ImageData = torch.load(imgdata_file +'testingdata.pt')
                
            self.Label = torch.load(imgdata_file +'test_Label.pt')[:]
            
            if datatype == 'real':
                self.EEGResponse = torch.load(data_file +'testeegdata_sub'+str(sub_idx)+'.pt')[:,:,:]
            elif datatype == 'shuffled':
                self.EEGResponse = torch.load(data_file +'shuffled_test_sub'+str(sub_idx)+'.pt')[:,:,:]
            else:
                self.EEGResponse = torch.load(data_file +'random_test_geometric.pt')[:,:,:]
                
            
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
    
EEG_Traindataset = EEGResponseDataset(sub_idx=args.sub_idx,arch=args.arch,datatype=args.datatype,train=True)
EEG_Testdataset = EEGResponseDataset(sub_idx=args.sub_idx,arch=args.arch,datatype=args.datatype,train=False)

TraindataLoader = DataLoader(EEG_Traindataset, batch_size=64,shuffle=True, num_workers=4)
TestdataLoader = DataLoader(EEG_Testdataset, batch_size=64,shuffle=False, num_workers=4)

def train(TraindataLoader,optimizer,model,awl,criterion_1,criterion_2):
    
    model.train()
    
    num_correct = 0
    awl.train()
    
    train_loss = 0
    batch_size = 0
    l1 = 0 #Loss for EEG prediction
    l2 = 0 #Loss for image classification
    
    for i_batch, sample_batched in enumerate(TraindataLoader):
        local_X = sample_batched[0].cuda()
        local_Y1 = sample_batched[1].cuda()
        local_Y2 =sample_batched[2].cuda()
            
        # compute gradient and do SGD step
        optimizer.zero_grad()
        
        # compute the model output
        with torch.set_grad_enabled(True):
            yhat_1,yhat_2 = model(local_X)
            yhat_1= torch.reshape(yhat_1,[yhat_1.size()[0],17,100])
            
            # calculate loss
            loss_1 = criterion_1(yhat_1, local_Y1)
            loss_2 = criterion_2(yhat_2, local_Y2)
            print('for train:',loss_1.dtype,loss_2.dtype)
            total_loss,a = awl(loss_1, loss_2)   # a is the vector of loss coefficients

            # backward
            total_loss.backward()
            optimizer.step()
            
            train_loss += total_loss.item()

            l1 += loss_1.item()
            l2 += loss_2.item()
            batch_size += yhat_1.size()[0]
            

            # measure accuracy 
            pred_category,indx_pred = yhat_2.max(1)
            num_correct += indx_pred.eq(local_Y2).sum().item()

            
            
    acc = num_correct/batch_size
    avg_trainloss = train_loss/batch_size
    avg_l1 = l1/batch_size
    avg_l2 =l2/batch_size
    print(f"Loss :::: {avg_trainloss}")
                
    return avg_trainloss,acc,avg_l1,avg_l2,a     

def test(TestdataLoader, model,awl,criterion_1,criterion_2):
    
    Predict_EEG = []
    
    test_loss = 0
    batch_size = 0
    num_correct = 0
    l1 = 0
    l2 = 0
    
    # switch to evaluate mode
    model.eval()
    awl.eval()
    
     
    with torch.no_grad():
        for i_batch, sample_batched in enumerate(TestdataLoader):
            local_X = sample_batched[0].cuda()
            local_Y1 = sample_batched[1].cuda()
            local_Y2 = sample_batched[2].cuda()
            
            
            # compute the model output
            yhat_1,yhat_2 = model(local_X)
            yhat_1= torch.reshape(yhat_1,[yhat_1.size()[0],17,100])
            # calculate loss
            loss_1 = criterion_1(yhat_1, local_Y1)
            loss_2 = criterion_2(yhat_2, local_Y2)
            print('for test:',loss_1,loss_2)
            total_loss,a = awl(loss_1, loss_2)
            
            test_loss += total_loss.item()
            l1 += loss_1.item()
            l2 += loss_2.item()
            batch_size += yhat_1.size()[0]
            #print(batch_size)
            
            
            
            pred_category,indx_pred = yhat_2.max(1)
            num_correct += (indx_pred == local_Y2).float().sum().item()
            
            Y = torch.Tensor.cpu(yhat_1)
            Predict_EEG.append(Y)
        
        avg_testloss = test_loss/batch_size
        avg_l1 = l1/batch_size
        avg_l2 = l2/batch_size
        acc = num_correct/batch_size
        Predict_EEG = torch.cat(Predict_EEG)
        print(
            f"Got {acc} with accuracy {float(num_correct) / float(batch_size) * 100:.2f}"
        )
    
        
    return Predict_EEG,avg_testloss,acc,avg_l1,avg_l2


if torch.cuda.device_count() > 1:
    print("Let's use", torch.cuda.device_count(), "GPUs!")
else:
    print("Let's use 1 GPU!")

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
elif args.archname == 'RNN_Bk3':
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
    
model_ft = torch.nn.DataParallel(model_ft)
model_ft.cuda()

awl = AutomaticWeightedLoss(2)
criterion_1=MSELoss()
criterion_2=CrossEntropyLoss()

#parameters to optimized
params_to_update = list(model_ft.parameters())
print("Params to learn:")
for name,param in model_ft.named_parameters():
    if param.requires_grad == True:
        print("\t",name)

        
optimizer_ft = Adam([
                {'params': params_to_update,"weight_decay":0},
                {'params': awl.parameters(), 'weight_decay': 0}
            ],lr=args.lr)

MaxEpoch = 200
min_loss = 50000
best_model = None
best_epoch = -1
train_batches = 64
test_batches = 64

#scheduler = LinearLR(optimizer_ft, start_factor=0.5, total_iters=4)
    
for epoch in range(MaxEpoch):
    [avg_trainloss,acc_train,train_l1,train_l2,a] = train(TraindataLoader,optimizer_ft,model_ft,awl,criterion_1,criterion_2)
    writer.add_scalar("Loss/train", avg_trainloss, epoch+1)
    writer.add_scalar("acc_train/train", acc_train, epoch+1)
    writer.add_scalar("loss1_train/train", train_l1, epoch+1)
    writer.add_scalar("loss2_train/train", train_l2, epoch+1)
    [Predict_EEG,avg_testloss,acc_test,test_l1,test_l2] = test(TestdataLoader, model_ft,awl,criterion_1,criterion_2)
    #scheduler.step()
    if avg_testloss <= min_loss:
        min_loss = avg_testloss
        best_model = deepcopy(model_ft.state_dict())
        best_epoch = epoch+1
    writer.add_scalar("Loss/test", avg_testloss, epoch+1)
    writer.add_scalar("acc_test/test", acc_test, epoch+1)
    writer.add_scalar("loss1_test/test", test_l1, epoch+1)
    writer.add_scalar("loss2_test/test", test_l2, epoch+1)
    writer.flush()
    
print("Best Epoch is: ", best_epoch , " with test loss: ", min_loss)
model_state_dict= model_ft.state_dict()


if args.arch == 'vit':
    if args.datatype != 'random':
        save_filename =  results_dir + '/' + args.datatype + '_zeeg_sub' + str(args.sub_idx) + '_vit_base16.pth'
    else:
        save_filename =  results_dir + '/' + args.datatype +  '_vit_base16.pth'
elif args.arch == 'resnet':
    if args.datatype != 'random':
        save_filename =  results_dir + '/' + args.datatype + '_zeeg_sub' + str(args.sub_idx) + '_resnet50.pth'
    else:
        save_filename =  results_dir + '/' + args.datatype + '_resnet50.pth'
        
if args.is_to_savefile == True:
    
    torch.save({
            'epoch': epoch,
            'model_state_dict': model_state_dict,
            'best_model': best_model,
            'optimizer_state_dict': optimizer_ft.state_dict(),
            'loss': avg_trainloss,
            'a':a,
            }, save_filename)

writer.close() 
