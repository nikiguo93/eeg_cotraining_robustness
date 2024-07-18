########################################

#24 architectures utilized in our paper

#######################################

import torch
import torchvision.models as models
import torch.nn.functional as F
import torch.nn as nn


#architecture using the 4th block feature for EEG prediction
class multi_output_model(torch.nn.Module):
    
    def __init__(self,modelname,categories,regression_out,frozen_layer=False):
        super(multi_output_model,self).__init__()
        
        model = models.__dict__[modelname](pretrained=True)
        in_features = model.fc.in_features
        self.features = torch.nn.ModuleList(model.children())[:-1]
        self.features = torch.nn.Sequential(*self.features)
            
        if frozen_layer:
            self.freeze_feature_layers()
        self.classification = torch.nn.Linear(in_features,categories)
        self.regression = torch.nn.Linear(in_features,regression_out)

            
    def forward(self,input_imgs):
        output = self.features(input_imgs)
        output = output.view(input_imgs.size(0), -1)
        output_classification = self.classification(output)
        output_regression = self.regression(output)
            
        output_regression =torch.reshape(output_regression,[output_regression.size()[0],17,100])
        return [output_regression,output_classification]
        
    
    def freeze_feature_layers(self):
        
        for n,p in self.features.named_parameters():
            p.requires_grad = False

            
#Architecture concatenating all the 4 block features for EEG prediction
class CustomResNet_1(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_1, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
        
        self.part_3 = torch.nn.Sequential(
                  *self.features_3,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(401408,256)
                 )  

        self.part_4 = torch.nn.Sequential(
                  *self.features_4,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(802816,256)
                 )      
        
        self.regression = torch.nn.Sequential(
                          torch.nn.ReLU(),
                          torch.nn.Linear(1024,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x1 = self.part_1(x)
        x2 = self.part_2(x)
        x3 = self.part_3(x)
        x4 = self.part_4(x)
        x_eeg = torch.cat([x1,x2,x3,x4],axis=1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        return x_eeg,x_img

#architecture concatenating the last two block features for EEG prediction
class CustomResNet_2(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_2, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
        

        
        self.regression = torch.nn.Sequential(
                          torch.nn.ReLU(),
                          torch.nn.Linear(512,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x1 = self.part_1(x)
        x2 = self.part_2(x)
        x_eeg = torch.cat([x1,x2],axis=1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)

        return x_eeg,x_img

#architecture concatenating the first two block features for EEG prediction   
class CustomResNet_3(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_3, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        
        self.part_3 = torch.nn.Sequential(
                  *self.features_3,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(401408,256)
                 )  

        self.part_4 = torch.nn.Sequential(
                  *self.features_4,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(802816,256)
                 )      
        
        self.regression = torch.nn.Sequential(
                          torch.nn.ReLU(),
                          torch.nn.Linear(512,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x3 = self.part_3(x)
        x4 = self.part_4(x)
        x_eeg = torch.cat([x3,x4],axis=1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        return x_eeg,x_img    
    
#architecture averaging across the last two block features for EEG prediction
class CustomResNet_4(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_4, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
          
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 256)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(256,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x1 = self.part_1(x).unsqueeze(1)
        x2 = self.part_2(x).unsqueeze(1)
        x_eeg = torch.cat([x1,x2],axis=1).unsqueeze(1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        return x_eeg,x_img
    
#architecture using the LSTM unit to predict EEG from the 2nd block features 
class CustomResNet_5(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_5, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        
        
        self.part_1 = torch.nn.Sequential(*self.features_3,
                            torch.nn.ReLU(),
                            torch.nn.Flatten(),
                            torch.nn.Linear(401408,256))
  
        self.lstm = torch.nn.LSTM(input_size=256, hidden_size=512,num_layers=3,batch_first=True)
        self.regression = torch.nn.Linear(512, 1700) 
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        x_eeg = self.part_1(x)
        x_eeg,hidden = self.lstm(x_eeg.unsqueeze(1))
        x_eeg = x_eeg.squeeze(1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        return x_eeg,x_img

#architecture adding RNN to the 4th block of ResNet50 for EEG prediction
class CustomResNet_6(torch.nn.Module):
    def __init__(self,modelname,times):
        super(CustomResNet_6, self).__init__()
        self.times = times
        self.resnet = models.resnet50(pretrained=True)
        self.resnet= torch.nn.ModuleList(self.resnet.children())[:-2]
        
        
        self.part_1 = torch.nn.Sequential(*self.resnet)
        self.skip = torch.nn.Conv2d(2048, 2048,kernel_size=1, stride=1, bias=False)
        self.norm_skip = torch.nn.BatchNorm2d(2048)
        self.nonlin1 = torch.nn.ReLU()
  
        self.regression = torch.nn.Sequential(
                          torch.nn.AdaptiveAvgPool2d((1, 1)),
                          torch.nn.Flatten(),
                          torch.nn.Linear(2048, 1700))
        
        self.classification = torch.nn.Sequential(
                        *self.part_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        out = self.part_1(x)
        
        for t in range(self.times):
            if t == 0:
                skip = self.norm_skip(self.skip(out))
            else:
                skip = out

            out = out + skip
            out = self.nonlin1(out)
        x_eeg = self.regression(out)
        x_img = self.classification(x)
        return x_eeg,x_img

    
#architecture adding RNN to the 2nd block of ResNet50 for EEG prediction.
class RNNBlock(torch.nn.Module):
    def __init__(self,out_channels,block):
        super(RNNBlock, self).__init__()
        
        self.resnet50 = models.resnet50(pretrained=True)

        if block == 'bk3':
            self.bk_1 = self.resnet50.layer3[0]
            self.bk = []
            for name, module in self.bk_1.named_children():
                if isinstance(module, torch.nn.Conv2d):
                    self.bk.append(module)
                if isinstance(module, torch.nn.ReLU):
                    self.bk.append(module)
                if isinstance(module, torch.nn.BatchNorm2d):
                    module = torch.nn.GroupNorm(32, module.num_features)
                    self.bk.append(module)
                if name == 'downsample':
                    continue
    
            self.bk = torch.nn.Sequential(*self.bk)
        else:
            self.bk_1 = self.resnet50.layer4[0]
            self.bk = []
            for name, module in self.bk_1.named_children():
                if isinstance(module, torch.nn.Conv2d):
                    self.bk.append(module)
                if isinstance(module, torch.nn.ReLU):
                    self.bk.append(module)
                if isinstance(module, torch.nn.BatchNorm2d):
                    module = torch.nn.GroupNorm(32, module.num_features)
                    self.bk.append(module)
                if name == 'downsample':
                    continue
    
            self.bk = torch.nn.Sequential(*self.bk)
        
        self.upsample = torch.nn.Sequential(
                             torch.nn.Upsample(scale_factor=(2.0, 2.0), mode='bilinear', align_corners=False),
                             torch.nn.Conv2d(out_channels *2,out_channels,kernel_size=(1, 1), stride=(1, 1), bias=False),
                             torch.nn.GroupNorm(32, out_channels),
                             torch.nn.ReLU())
        
        self.after_upsample = torch.nn.Sequential(
                              torch.nn.GroupNorm(32, out_channels),
                              torch.nn.ReLU())        
       
    def forward(self,prev_state,prev_out):
        
        self.prev_state = prev_state
        self.prev_out = prev_out
        fed_inp = self.upsample(prev_state)
        new_inp = prev_out + fed_inp
        print(new_inp.size())
        new_inp = self.after_upsample(new_inp)
                

        new_state = self.bk(new_inp)
        new_output = new_state
        return new_output, new_state

class RensetRNN_1(torch.nn.Module):
    def __init__(self, times,out_features=1700):
        super(RensetRNN_1, self).__init__()
        self.times = times
        self.resnet50 = models.resnet50(pretrained=True)
        
        self.part_bk2= torch.nn.ModuleList(self.resnet50.children())[:-4]

        self.bk3 = RNNBlock(out_channels=512,block='bk3')
        self.bk4 = RNNBlock(out_channels=1024,block='bk4')
        
        
        self.features_bk2 = torch.nn.Sequential(*self.part_bk2)
        
        self.nonlin = torch.nn.ReLU()
        
        self.regression = torch.nn.Sequential(
                          torch.nn.AdaptiveAvgPool2d((1, 1)),
                          torch.nn.Flatten(),
                          torch.nn.Linear(2048, out_features))
        
        self.classification = torch.nn.Sequential(
                        *self.part_bk2,
                        self.resnet50.layer3,
                        self.resnet50.layer4,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
       
    def forward(self, x):
        
        x_img = self.classification(x)
        
        inp = self.features_bk2(x)
        outputs = {'features_bk2': inp}
        states = {}
        blocks = ['features_bk2', 'bk3', 'bk4']

        for block in blocks[1:]:
            print(block)
            if block == 'bk3':  # at t=0 input to V1 is the image
                this_inp = outputs['features_bk2']
                this_state = torch.zeros([len(outputs['features_bk2']), 1024, 14, 14]).cuda()
            else:  # at t=0 there is no input yet to V2 and up
                this_inp = torch.zeros([len(outputs['features_bk2']), 1024, 14, 14]).cuda()
                this_state = torch.zeros([len(outputs['features_bk2']), 2048, 7, 7]).cuda()
            new_output,new_state = getattr(self, block)(this_state,this_inp)
            outputs[block] = new_output
            states[block] = new_state

        for t in range(1, self.times):
            new_outputs = {'features_bk2': inp}
            for block in blocks[1:]:
                prev_block = blocks[blocks.index(block) - 1]
                prev_output = outputs[prev_block]
                prev_state = states[block]

                new_output,new_state = getattr(self, block)(prev_state,prev_output)
                
                new_outputs[block] = new_output
                states[block] = new_state
            outputs = new_outputs

        x_eeg = self.regression(outputs['bk4'])
        return x_eeg,x_img

#Architecture adding transformer encoder to the 4th block of ResNet50 for EEG prediction.
class CustomResNet_7(torch.nn.Module):
    def __init__(self,modelname,emb_size,nhead,dropout,num_layer):
        super(CustomResNet_7, self).__init__()
        
        self.resnet = models.resnet50(pretrained=True)
        self.resnet= torch.nn.ModuleList(self.resnet.children())[:-2] 
        self.part_1 = torch.nn.Sequential(*self.resnet)
        
        self.conv1_reg = torch.nn.Sequential(
                            torch.nn.Conv2d(2048, 256,kernel_size=1, stride=1, bias=False),
                            torch.nn.BatchNorm2d(256),
                            torch.nn.ReLU())
        
  
        encoder_layer = torch.nn.TransformerEncoderLayer(emb_size,nhead = nhead,dropout=dropout)
    
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers = num_layer)
        
        self.regression = torch.nn.Sequential(
                              torch.nn.Flatten(),
                              torch.nn.Linear(12544, 1700))
        
        self.classification = torch.nn.Sequential(
                        *self.part_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        eeg_features = self.part_1(x)
        eeg_features = self.conv1_reg(eeg_features)
        print(eeg_features.size())
        eeg_features = eeg_features.permute(0, 2, 3, 1)
        eeg_features = eeg_features.view(eeg_features.size(0), -1, eeg_features.size(-1))
        print(eeg_features.size())
        print(eeg_features.permute(1,0,2).size())
        
        out_feat = self.transformer_encoder(eeg_features.permute(1,0,2)).permute(1,0,2)
        print(out_feat.size())
        x_eeg = self.regression(out_feat)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img

#architecture averaging output of all the 4 block features for EEG prediction.
class CustomResNet_8(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_8, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
        
        self.part_3 = torch.nn.Sequential(
                  *self.features_3,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(401408,256)
                 )  

        self.part_4 = torch.nn.Sequential(
                  *self.features_4,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(802816,256)
                 )      
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 256)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(256,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x1 = self.part_1(x).unsqueeze(1)
        x2 = self.part_2(x).unsqueeze(1)
        x3 = self.part_3(x).unsqueeze(1)
        x4 = self.part_4(x).unsqueeze(1)
        x_eeg = torch.cat([x1,x2,x3,x4],axis=1).unsqueeze(1)
        print(x_eeg.size())
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        
        return x_eeg,x_img
    
#architecture adding RNN to 3rd block of ResNet50 for EEG prediction.
class RensetRNN_2(torch.nn.Module):
    def __init__(self, times,out_features=1700):
        super(RensetRNN_2, self).__init__()
        self.times = times
        self.resnet50 = models.resnet50(pretrained=True)
        
        self.part_bk3= torch.nn.ModuleList(self.resnet50.children())[:-3]

        self.bk4 = RNNBlock(out_channels=1024,block='bk4')
        
        
        self.features_bk3 = torch.nn.Sequential(*self.part_bk3)
        
        self.nonlin = torch.nn.ReLU()
        
        self.regression = torch.nn.Sequential(
                          torch.nn.AdaptiveAvgPool2d((1, 1)),
                          torch.nn.Flatten(),
                          torch.nn.Linear(2048, out_features))
        
        self.classification = torch.nn.Sequential(
                        *self.part_bk3,
                        self.resnet50.layer4,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
       
    def forward(self, x):
        
        x_img = self.classification(x)
        
        inp = self.features_bk3(x)
        outputs = {'features_bk3': inp}
        states = {}
        blocks = ['features_bk3', 'bk4']

        for block in blocks[1:]:
            print(block)
            if block == 'bk4':  # at t=0 input to V1 is the image
                this_inp = outputs['features_bk3']
                this_state = torch.zeros([len(outputs['features_bk3']), 2048, 7, 7]).cuda()

            new_output,new_state = getattr(self, block)(this_state,this_inp)
            outputs[block] = new_output
            states[block] = new_state

        for t in range(1, self.times):
            new_outputs = {'features_bk3': inp}
            for block in blocks[1:]:
                prev_block = blocks[blocks.index(block) - 1]
                prev_output = outputs[prev_block]
                prev_state = states[block]

                new_output,new_state = getattr(self, block)(prev_state,prev_output)
                
                new_outputs[block] = new_output
                states[block] = new_state
            outputs = new_outputs

        x_eeg = self.regression(outputs['bk4'])
        return x_eeg,x_img
    
#architecture using LSTM unit to predict EEG from 1st block features.
class CustomResNet_9(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_9, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        
        self.part_1 = torch.nn.Sequential(*self.features_4,
                            torch.nn.ReLU(),
                            torch.nn.Flatten(),
                            torch.nn.Linear(802816,256))
  
        self.lstm = torch.nn.LSTM(input_size=256, hidden_size=512,num_layers=3,batch_first=True)
        self.regression = torch.nn.Linear(512, 1700) 
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        x_eeg = self.part_1(x)
        x_eeg,hidden = self.lstm(x_eeg.unsqueeze(1))
        x_eeg = x_eeg.squeeze(1)
        x_eeg = self.regression(x_eeg)
        print(x_eeg.size())
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
    
#Architecture concatenating the last three block features for EEG prediction.
class CustomResNet_10(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_10, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
        self.part_3 = torch.nn.Sequential(
                  *self.features_3,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(401408,256)
                 )
        
        self.regression = torch.nn.Sequential(
                          torch.nn.ReLU(),
                          torch.nn.Linear(768,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        x1 = self.part_1(x)
        x2 = self.part_2(x)
        x3 = self.part_3(x)
        x_eeg = torch.cat([x1,x2,x3],axis=1)
        print(x_eeg.size())
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)

        return x_eeg,x_img
    
#architecture averaging features of the last three block for EEG prediction.
class CustomResNet_11(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_11, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
        self.part_3 = torch.nn.Sequential(
                  *self.features_3,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(401408,256)
                 )
          
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 256)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(256,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        x1 = self.part_1(x).unsqueeze(1)
        x2 = self.part_2(x).unsqueeze(1)
        x3 = self.part_3(x).unsqueeze(1)
        x_eeg = torch.cat([x1,x2,x3],axis=1).unsqueeze(1)
        print(x_eeg.size())
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
    



#Architecture concatenating the last two blocks and then adding a RNN to predict EEG from the concatenated features.
class CustomResNet_12(torch.nn.Module):
    def __init__(self,modelname,times):
        super(CustomResNet_12, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        
        self.times = times
        
        self.part_1 = torch.nn.Sequential(*self.features_1,
                            torch.nn.ReLU())
        self.fc_1 = torch.nn.Sequential(
                            torch.nn.Flatten(),
                            torch.nn.Linear(100352,256))
        
        self.part_2 = torch.nn.Sequential(*self.features_2,
                            torch.nn.ReLU(),
                            torch.nn.Flatten(),
                            torch.nn.Linear(200704,256))
        
        
        self.skip_4 = torch.nn.Conv2d(2048, 2048,kernel_size=1, stride=1, bias=False)
        self.norm_skip_4 = torch.nn.BatchNorm2d(2048)
        self.nonlin1 = torch.nn.ReLU()
        
    
        self.regression = torch.nn.Sequential(
                          torch.nn.ReLU(),
                          torch.nn.Linear(512,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        x1 = self.part_1(x)
        out_2 = self.part_2(x)
        for t in range(self.times):
            if t == 0:
                skip_41 = self.norm_skip_4(self.skip_4(x1))
            else:
                skip_41 = x1

            x1 = x1 + skip_41
            out_1 = self.nonlin1(x1)
        
        out_1 = self.fc_1(out_1)
        
        x_eeg = torch.cat([out_1,out_2],axis=1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img

#Architecture averaging the last two block features and then adding a RNN to predict EEG from the concatenated features.
class CustomResNet_13(torch.nn.Module):
    def __init__(self,modelname,times):
        super(CustomResNet_13, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        
        self.times = times
        
        self.part_1 = torch.nn.Sequential(*self.features_1,
                            torch.nn.ReLU())
        self.fc_1 = torch.nn.Sequential(
                            torch.nn.Flatten(),
                            torch.nn.Linear(100352,256))
        
        self.part_2 = torch.nn.Sequential(*self.features_2,
                            torch.nn.ReLU(),
                            torch.nn.Flatten(),
                            torch.nn.Linear(200704,256))
        
        
        self.skip_4 = torch.nn.Conv2d(2048, 2048,kernel_size=1, stride=1, bias=False)
        self.norm_skip_4 = torch.nn.BatchNorm2d(2048)
        self.nonlin1 = torch.nn.ReLU()
        
    
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 256)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(256,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        x1 = self.part_1(x)
        out_2 = self.part_2(x).unsqueeze(1)
        #print(out_2.size())
        for t in range(self.times):
            if t == 0:
                skip_41 = self.norm_skip_4(self.skip_4(x1))
            else:
                skip_41 = x1

            x1 = x1 + skip_41
            out_1 = self.nonlin1(x1)
        
        out_1 = self.fc_1(out_1).unsqueeze(1)
        #print(out_1.size())
        
        x_eeg = torch.cat([out_1,out_2],axis=1).unsqueeze(1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        #print(x_eeg.shape)
        #print(x_img.shape)
        return x_eeg,x_img   

    
#Transformer as EEG predictor, using the 2nd block features. 
class CustomResNet_14(torch.nn.Module):
    def __init__(self,modelname,emb_size,nhead,dropout,num_layer):
        super(CustomResNet_14, self).__init__()
        
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet= torch.nn.ModuleList(self.resnet50.children())[:-4] 
        self.part_1 = torch.nn.Sequential(*self.resnet)
        self.feat= torch.nn.ModuleList(self.resnet50.children())[:-2] 
        self.part_2 = torch.nn.Sequential(*self.feat)
        
        self.conv1_reg = torch.nn.Sequential(
                            torch.nn.Conv2d(512, 256,kernel_size=3, stride=3, bias=False),
                            torch.nn.BatchNorm2d(256),
                            torch.nn.ReLU())
        
  
        encoder_layer = torch.nn.TransformerEncoderLayer(emb_size,nhead = nhead,dropout=dropout)
    
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers = num_layer)
        
        self.regression = torch.nn.Sequential(
                              torch.nn.Flatten(),
                              torch.nn.Linear(20736, 1700))
        
        self.classification = torch.nn.Sequential(
                        *self.part_2,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        eeg_features = self.part_1(x)
        eeg_features = self.conv1_reg(eeg_features)
        print(eeg_features.size())
        eeg_features = eeg_features.permute(0, 2, 3, 1)
        eeg_features = eeg_features.view(eeg_features.size(0), -1, eeg_features.size(-1))
        print(eeg_features.size())
        print(eeg_features.permute(1,0,2).size())
        
        out_feat = self.transformer_encoder(eeg_features.permute(1,0,2)).permute(1,0,2)
        print(out_feat.size())
        x_eeg = self.regression(out_feat)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img

#Transformer as EEG predictor, using the 1st block features of ResNet50
class CustomResNet_15(torch.nn.Module):
    def __init__(self,modelname,emb_size,nhead,dropout,num_layer):
        super(CustomResNet_15, self).__init__()
        
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet= torch.nn.ModuleList(self.resnet50.children())[:-5] 
        self.part_1 = torch.nn.Sequential(*self.resnet)
        self.feat= torch.nn.ModuleList(self.resnet50.children())[:-2] 
        self.part_2 = torch.nn.Sequential(*self.feat)
        
        self.conv1_reg = torch.nn.Sequential(
                            torch.nn.Conv2d(256, 256,kernel_size=6, stride=6, bias=False),
                            torch.nn.BatchNorm2d(256),
                            torch.nn.ReLU())
        
  
        encoder_layer = torch.nn.TransformerEncoderLayer(emb_size,nhead = nhead,dropout=dropout)
    
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers = num_layer)
        
        self.regression = torch.nn.Sequential(
                              torch.nn.Flatten(),
                              torch.nn.Linear(20736, 1700))
        
        self.classification = torch.nn.Sequential(
                        *self.part_2,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        eeg_features = self.part_1(x)
        eeg_features = self.conv1_reg(eeg_features)
        print(eeg_features.size())
        eeg_features = eeg_features.permute(0, 2, 3, 1)
        eeg_features = eeg_features.view(eeg_features.size(0), -1, eeg_features.size(-1))
        print(eeg_features.size())
        print(eeg_features.permute(1,0,2).size())
        
        out_feat = self.transformer_encoder(eeg_features.permute(1,0,2)).permute(1,0,2)
        print(out_feat.size())
        x_eeg = self.regression(out_feat)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
    
#self-attention layer
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert (
            self.head_dim * num_heads == embed_size
        ), "Embedding size needs to be divisible by the number of heads"

        # Linear transformations for Q, K, V
        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)

        # Final linear transformation after concatenation
        self.fc_out = nn.Linear(num_heads * self.head_dim, embed_size)

    def forward(self, values, keys, query, mask):
        N = query.shape[0]

        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        # Split the embedding into self.num_heads different pieces
        values = values.reshape(N, value_len, self.num_heads, self.head_dim)
        keys = keys.reshape(N, key_len, self.num_heads, self.head_dim)
        queries = query.reshape(N, query_len, self.num_heads, self.head_dim)

        # Linear transformations
        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(queries)

        # Scaled dot-product attention
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = F.softmax(energy / (self.embed_size ** (1 / 2)), dim=3)

        # Weighted sum of values
        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
            N, query_len, self.num_heads * self.head_dim
        )

        # Final linear transformation after concatenation
        out = self.fc_out(out)

        return out

#concatnenate the last two blocks and then add a self-attention layer 
class CustomResNet_16(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_16, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        
        self.multihead_attention = MultiHeadAttention(256,4)
        
        self.part_1 = torch.nn.Sequential(
                  *self.features_1,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(100352,256)
                 ) 
  
        self.part_2 = torch.nn.Sequential(
                  *self.features_2,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(200704,256)
                 ) 
          
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 256)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(256,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x1 = self.part_1(x).unsqueeze(1)
        x2 = self.part_2(x).unsqueeze(1)
        x_eeg = torch.cat([x1,x2],axis=1)
        x_eeg = self.multihead_attention(x_eeg, x_eeg, x_eeg, mask=None).unsqueeze(1)
        print(x_eeg.size())
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
    
class PAM_Module(nn.Module):
    """ Position attention module"""

    # Ref from SAGAN
    def __init__(self, in_dim):
        super(PAM_Module, self).__init__()
        self.chanel_in = in_dim

        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X (HxW) X (HxW)
        """
        m_batchsize, C, height, width = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width * height)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width * height)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, height, width)

        out = self.gamma * out + x
        return out
    
class CAM_Module(nn.Module):
    """ Channel attention module"""

    def __init__(self, in_dim):
        super(CAM_Module, self).__init__()
        self.chanel_in = in_dim

        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X C X C
        """
        m_batchsize, C, height, width = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy) - energy
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(m_batchsize, C, height, width)

        out = self.gamma * out + x
        return out
    
#add a channel-spatial attention layer to the 4th block for EGE prediction.
class CustomResNet_17(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_17, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        #self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        
        self.feat = torch.nn.Sequential(
                  *self.features_1)
        
        self.pam = PAM_Module(2048)
        self.cam = CAM_Module(2048)
          
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 1)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(4096,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x_ = self.feat(x)
        x1 = self.pam(x_)
        x2 = self.cam(x_)
        #x_eeg = x1 + x2
        x_eeg = torch.cat([x1,x2],axis=1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
    
#Transformer encoder as EEG predictor, using the 3rd block features.
class CustomResNet_20(torch.nn.Module):
    def __init__(self,modelname,emb_size,nhead,dropout,num_layer):
        super(CustomResNet_20, self).__init__()
        
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet= torch.nn.ModuleList(self.resnet50.children())[:-3] 
        self.part_1 = torch.nn.Sequential(*self.resnet)
        self.feat= torch.nn.ModuleList(self.resnet50.children())[:-2] 
        self.part_2 = torch.nn.Sequential(*self.feat)
        
        self.conv1_reg = torch.nn.Sequential(
                            torch.nn.Conv2d(1024, 256,kernel_size=2, stride=2, bias=False),
                            torch.nn.BatchNorm2d(256),
                            torch.nn.ReLU())
        
  
        encoder_layer = torch.nn.TransformerEncoderLayer(emb_size,nhead = nhead,dropout=dropout)
    
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers = num_layer)
        
        self.regression = torch.nn.Sequential(
                              torch.nn.Flatten(),
                              torch.nn.Linear(12544, 1700))
        
        self.classification = torch.nn.Sequential(
                        *self.part_2,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))
        
           
    def forward(self, x):
        
        eeg_features = self.part_1(x)
        eeg_features = self.conv1_reg(eeg_features)
        print(eeg_features.size())
        eeg_features = eeg_features.permute(0, 2, 3, 1)
        eeg_features = eeg_features.view(eeg_features.size(0), -1, eeg_features.size(-1))
        print(eeg_features.size())
        print(eeg_features.permute(1,0,2).size())
        
        out_feat = self.transformer_encoder(eeg_features.permute(1,0,2)).permute(1,0,2)
        print(out_feat.size())
        x_eeg = self.regression(out_feat)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img

##adding a channel-spatial attention layer to the 3rd block of ResNet50 for EEG prediction.
class CustomResNet_18(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_18, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        
        self.feat = torch.nn.Sequential(
                  *self.features_2)
        
        self.pam = PAM_Module(1024)
        self.cam = CAM_Module(1024)
          
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 1)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(2048,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x_ = self.feat(x)
        x1 = self.pam(x_)
        x2 = self.cam(x_)
        #x_eeg = x1 + x2
        x_eeg = torch.cat([x1,x2],axis=1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img

##adding channel-spatial attention layer as EEG predictor, using the 2nd block features.
class CustomResNet_19(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_19, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-4]
        
        self.feat = torch.nn.Sequential(
                  *self.features_2)
        
        self.pam = PAM_Module(512)
        self.cam = CAM_Module(512)
          
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 1)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(1024,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x_ = self.feat(x)
        x1 = self.pam(x_)
        x2 = self.cam(x_)
        #x_eeg = x1 + x2
        x_eeg = torch.cat([x1,x2],axis=1)
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
    
#concatenate the first two block features and then add a self-attention layer as EEG predictor.
class CustomResNet_21(torch.nn.Module):
    def __init__(self,modelname):
        super(CustomResNet_21, self).__init__()
        resnet50 = models.__dict__[modelname](pretrained=True)
        
        self.features_1= torch.nn.ModuleList(resnet50.children())[:-2]
        self.features_2= torch.nn.ModuleList(resnet50.children())[:-3]
        self.features_3= torch.nn.ModuleList(resnet50.children())[:-4]
        self.features_4= torch.nn.ModuleList(resnet50.children())[:-5]
        
        
        self.part_3 = torch.nn.Sequential(
                  *self.features_3,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(401408,256)
                 )  

        self.part_4 = torch.nn.Sequential(
                  *self.features_4,
                  torch.nn.ReLU(),
                  torch.nn.Flatten(),
                  torch.nn.Linear(802816,256)
                 )      
        
        
        self.multihead_attention = MultiHeadAttention(256,4)
        
        
        self.regression =torch.nn.Sequential(
                      torch.nn.ReLU(),
                      torch.nn.AdaptiveAvgPool2d((1, 256)),
                      torch.nn.Flatten(),
                      torch.nn.Linear(256,1700))
        
        self.classification = torch.nn.Sequential(
                        *self.features_1,
                        torch.nn.AdaptiveAvgPool2d((1, 1)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(2048,1654))

        
           
    def forward(self, x):
        
        x1 = self.part_3(x).unsqueeze(1)
        x2 = self.part_4(x).unsqueeze(1)
        x_eeg = torch.cat([x1,x2],axis=1)
        x_eeg = self.multihead_attention(x_eeg, x_eeg, x_eeg, mask=None).unsqueeze(1)
        print(x_eeg.size())
        #x_eeg = x_eeg.view(x_eeg.size(0),-1)
        x_eeg = self.regression(x_eeg)
        x_img = self.classification(x)
        print(x_eeg.shape)
        print(x_img.shape)
        return x_eeg,x_img
