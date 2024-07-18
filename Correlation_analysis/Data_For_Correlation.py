import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import pandas as pd
import pickle

#reproducibiliry
torch.cuda.manual_seed(0)
torch.manual_seed(0)

#arguments for 3 training seeds and different adversarial attacks
parser = argparse.ArgumentParser()
parser.add_argument('--seed', default=[0,17,337], type=int)
parser.add_argument('--attacktype', default='L2PGD', type=str) #LinfPGD/L2Carlin

args = parser.parse_args()


#architecture name in the paper
dir_name =['CNN_Bk4','CNN(concat)_Bk12','CNN(concat)_Bk1234','CNN(avg)_Bk1234','CNN(concat)_Bk34','CNN(avg)_Bk34', 'CNN(concat)_Bk234','CNN(avg)_Bk234','RNN(concat)_Bk34','RNN(avg)_Bk34','RNN(LSTM)_Bk2','RNN(LSTM)_Bk1','RNN_Bk4','RNN_Bk2','RNN_Bk3','Trans_Bk4','Trans_Bk1','Trans_Bk2','Trans_Bk3','Att(concat)_Bk34','Att(concat)_Bk12','Att_Bk4','Att_Bk3','Att_Bk2']

#architecture initialized with 3 training seeds
dir_list_0 = []
dir_list_1 = []
dir_list_2 = []
for i in dir_name:
    dir_list_0.append(i + '_seed=' + str(args.seed[0]))
    dir_list_1.append(i + '_seed=' + str(args.seed[1]))
    dir_list_2.append(i + '_seed=' + str(args.seed[2]))

    
#get EEG prediction accuracy and corresponding robust accuracy under selected epsilons
def get_coeff_acc(dir_list,path):
    k = {}
    for i in dir_list:
        dataname = os.path.join(path,i,'pearson_coeff.npy')
        a = np.load(dataname)[:,29:34].mean(1).mean()  #from 0.09s to 0.14s
        #a = np.load(dataname)[:,25:50].mean(1).mean() #from 0.05s to 0.30s
        #a = np.load(dataname)[:,30:32].mean(1).mean() # sliding window from 0.10s to 0.12s
        
        C = []
        
        # robust accuracy of Baseline model under different epsilons
        robustness_name_baseline = os.path.join(path,dir_list[0],args.attacktype + '_robust_acc_sub0.npy')
        b_baseline = np.load(robustness_name_baseline,allow_pickle=True)  
        
        if args.attacktype == 'L2PGD':
            # We pick up robust accuracy under high attack strength for correlation analysis
            rob_acc_baseline = b_baseline.item()['rob_baseline'][7:14]  
            
        elif args.attacktype == 'LinfPGD':
            rob_acc_baseline = b_baseline.item()['rob_baseline'][9:17]
            
        else:
            rob_acc_baseline = b_baseline.item()['rob_baseline'][16:25]
        
        for j in range(10): #10 subjects
            
            #robust accuracy of model co-trained on different subject EEG signals
            robustness_name_DTL = os.path.join(path,i,args.attacktype + '_robust_acc_sub'+ str(j)+'.npy')
            b = np.load(robustness_name_DTL,allow_pickle=True)
            
            if args.attacktype == 'L2PGD':
                #pick up robust accuracy under high epsilon
                rob_acc_multi_real = b.item()['rob_multi_real'][7:14]
                
            elif args.attacktype == 'LinfPGD':
                rob_acc_multi_real = b.item()['rob_multi_real'][9:17]
                
            else:
                rob_acc_multi_real = b.item()['rob_multi_real'][16:25]
            
            #averaged across subjects
            c = (rob_acc_multi_real - rob_acc_baseline).mean()
            C.append(c)
            
        C = np.asarray(C).mean()
        k[i] = [a,C]
    return k

path = 'multi_seeds/'

#get (PCC, Avg_Gain)
k_0 = get_coeff_acc(dir_list_0,path)
k_1 = get_coeff_acc(dir_list_1,path)
k_2 = get_coeff_acc(dir_list_2,path)

X = []
Y = []
for i in dir_list_0:
    X.append(k_0[i][0]) 
    Y.append(k_0[i][1])

X_1 = []
Y_1 = []
for i in dir_list_1:
    X_1.append(k_1[i][0]) 
    Y_1.append(k_1[i][1])
    
X_2 = []
Y_2 = []
for i in dir_list_2:
    X_2.append(k_2[i][0]) 
    Y_2.append(k_2[i][1])

#averaged across training seeds
X_mean = np.array([X,X_1,X_2]).mean(0)
Y_mean = np.array([Y,Y_1,Y_2]).mean(0)

cluster = ['CNN']*8 + ['RNN']*7 + ['Transformer']*4 + ['Attention Layer']*5
style = ['4th block']*1 + ['others']*1 + ['3rd and 4th block']*8 + ['others']*2 + ['4th block']*1+ ['others']*2 + ['4th block']*1 + ['others']*3 + ['3rd and 4th block']*1 + ['others']*1 +['4th block']*1 + ['others']*2


df = pd.DataFrame({'PCC': X_mean.reshape(24),
                   'Avg Gain': Y_mean.reshape(24),
                   'Arch': dir_name,
                  'Cluster': cluster,
                  'Features':style})

filename = args.attacktype + '.pkl'
with open(filename, 'wb') as f:
    pickle.dump(df, f)
    
    
'''
#linear fitting

from scipy import stats


X_mean = df['PCC']
Y_mean = df['Avg Gain']
slope, intercept, r_value, p_value, stderr = stats.linregress(X_mean, Y_mean)
print(slope, intercept,p_value)
print(f"R-squared: {r_value**2:.6f}")
'''
