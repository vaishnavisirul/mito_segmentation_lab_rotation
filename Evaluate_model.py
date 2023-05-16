import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
import torch_em
# import DiceLoss
from torch_em.loss.dice import dice_score
# Test set = VNC
pred11 = "/scratch1/users/vvelaga/lab_work/kasturi_pred_lucchi_more_labels.pt"
pred_kusturi = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/VNC_pred_Kusturi.pt"
pred_kusturi_lucchi = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/VNC_pred_Kusturi_lucchi.pt"
pred_lucchi = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/VNC_pred_lucchi.pt"
#lucchi_pred_kasturi
# Test set = Lucchi#/scratch1/users/vvelaga/lab_work
Lucchi_pred_kasturi = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/lucchi_pred_kasturi.pt"
Lucchi_pred_vnc = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/lucchi_pred_vnc.pt"
Lucchi_pred_kasturi_vnc = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/lucchi_pred_kasturi_vnc.pt"
# Kasturi
Kasturi_pred_vnc = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/kasturi_pred_vnc.pt"
Kasturi_pred_lucchi = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/kasturi_pred_lucchi.pt"
Kasturi_pred_lucchi_vnc = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/Kasturi_pred_lucchi_vnc.pt"
# Test set = VNC with more labels
pred_kusturi_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/VNC_pred_Kusturi_more_labels.pt"
pred_kusturi_lucchi_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/VNC_pred_Kusturi_lucchi_more_labels.pt"
pred_lucchi_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/VNC_pred_lucchi_more_labels.pt"
#lucchi_pred_kasturi_more_labels

# Test set = Kasthuri with more labels
kasthuri_pred_lucchi_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/kasturi_pred_lucchi_more_labels.pt"
kasthuri_pred_vnc_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/kasturi_pred_vnc_more_labels.pt"
kasthuti_pred_lucchi_vnc_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/kasturi_pred_lucchi_vnc_more_labels.pt"

# Test set = Lucchi with more labels
lucchi_pred_kasturi_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/lucchi_pred_kasturi_more_labels.pt"
lucchi_pred_vnc_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/lucchi_pred_vnc_more_labels.pt"
lucchi_pred_kasthuri_vnc_more_labels = "/scratch1/users/vvelaga/lab_work/torch-em-main/experiments/shallow2deep/em-mitochondria/lucchi_pred_vnc_kasturi_more_labels.pt"

texting = "/scratch1/users/vvelaga/lab_work/vnc_pred_lucchi_ifew_labels_2d.pt"
ground_truth_path = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/mito/vnc/"
ground_truth_vnc = ['vnc_train.h5']
ilastik_prediction = ["lucchi_train-raw_Probabilities.h5"]

vnc_prediction_root = "/scratch1/users/vvelaga/lab_work/torch-em-main/"
vnc_prediction = ["vnc_train-raw_Probabilities_few_labels_2d.h5"]

#pred_kusturi = "C:/Users/sirul/OneDrive/Documents/Masters_Applied_Data_Science/Lab_Rotation/data/experiments/shallow2deep/em-mitochondria/VNC_pred_Kusturi.pt"
#pred_kusturi_lucchi = "C:/Users/sirul/OneDrive/Documents/Masters_Applied_Data_Science/Lab_Rotation/data/experiments/shallow2deep/em-mitochondria/VNC_pred_Kusturi_lucchi.pt"
#pred_lucchi = "C:/Users/sirul/OneDrive/Documents/Masters_Applied_Data_Science/Lab_Rotation/data/experiments/shallow2deep/em-mitochondria/VNC_pred_lucchi.pt"

#ground_truth_path = "C:/Users/sirul/OneDrive/Documents/Masters_Applied_Data_Science/Lab_Rotation/data/scratch/vvelaga/s2d-mitochondria/vnc/"
#ground_truth_vnc = ['vnc_train.h5']
#
#vnc_prediction_root = "C:/Users/sirul/OneDrive/Documents/Masters_Applied_Data_Science/Lab_Rotation/data/scratch/vvelaga/s2d-mitochondria/vnc/"
#ilastik_prediction = ["vnc_train-raw_Probabilities.h5"]

with h5py.File(os.path.join(ground_truth_path, ground_truth_vnc[0])) as f:
    g = f.keys()  #
    print(g)
    gt_vnc = f['labels'][:, :]
    gt_raw = f['raw'][:, :, :]
    print(gt_raw.shape)#Lucchi = (165, 768, 1024)
    print(gt_vnc.shape)

with h5py.File(os.path.join(vnc_prediction_root, vnc_prediction[0])) as f:
    rf_pred = f["exported_data"][...,0]

def evaluation_pred(y_true,y_pred):
    pred_img = torch.load(y_pred)
  #  print(pred_img.shape)

    dice = []
   # pred_img = y_pred

    threshold = 0
    binarized = []
    for i in range(y_true.shape[0]):
        im = y_true[i]
        im[im > threshold] = 1
        im[im != 1] = 0
        binarized.append(im)

    fig, axes = plt.subplots(1,4)

    axes[0][1].imshow(pred_img[0][0,0,:,:])
    axes[0][1].set_title('Predicted Image')

    axes[0][0].imshow(y_true[0])
    axes[0][0].set_title('Ground Truth label')

    axes[0][2].imshow(gt_raw[0])
    axes[0][2].set_title('Raw Image')
    print('gisiiiiiiiiiiiiiiiiiii')

    axes[0][3].imshow(rf_pred[0])
    axes[0][3].set_title('Ilastik label ')
    plt.show()
    plt.savefig('my_plot.png')

    for i in range(len(binarized)):
        print(i)
       # data = np.resize(pred_img[i], (1024,1024))
       # print(data.shape)
        #bin_data = np.resize(binarized[i],(1024,1024))
        #print(bin_data.shape)
        score = dice_score(torch.Tensor(binarized[i]), torch.Tensor(pred_img[i]),
                             channelwise=False)
        print(score)
        dice.append(score)
        
    return np.mean(dice)

if __name__ == "__main__":#kasthuri_pred_vnc_more_labels
  #  lucchi_score1 = evaluation_pred(gt_vnc, kasthuri_pred_lucchi_more_labels)  # 0.09787564
    lucchi_score2 = evaluation_pred(gt_vnc, texting)  # 0.09787564
 
    print(lucchi_score2)
   

'''
  lucchi_score = evaluation_pred(gt_vnc,pred_lucchi)
  kasturi_lucchi_score = evaluation_pred(gt_vnc,pred_kusturi_lucchi)
  kasturi_score = evaluation_pred(gt_vnc,pred_kusturi)
  print('lucchi Dice score: ', lucchi_score)
  print('Kasturi Lucchi Dice score: ', kasturi_lucchi_score)
  print('Kasturi Dice score: ', kasturi_score)

  #More labels:
  print('Evaluation Results after adding more labels')
  lucchi_score_more_label = evaluation_pred(gt_vnc, pred_lucchi_more_labels)
  kasturi_lucchi_score_more_label = evaluation_pred(gt_vnc, pred_kusturi_lucchi_more_labels)
  kasturi_score_more_label = evaluation_pred(gt_vnc, pred_kusturi_more_labels)
  print('lucchi Dice score: ', lucchi_score_more_label)
  print('Kasturi Lucchi Dice score: ', kasturi_lucchi_score_more_label)
  print('Kasturi Dice score: ', kasturi_score_more_label)
'''

# Ground truth vs, Ilastik
#    lucchi_score1 = evaluation_pred(gt_vnc, rf_pred)# 0.09787564
# 0.43524113

## RF ILASTIK PREDICTIONS vs. PREDICTIONS- Evaluate the ilastik Predictions
#  lucchi_score1 = evaluation_pred(gt_vnc,rf_pred)
#   kasturi_lucchi_score1 = evaluation_pred(rf_pred, pred_kusturi_lucchi)
#  kasturi_score1 = evaluation_pred(rf_pred, pred_kusturi)
#  print(lucchi_score1)
#    print(kasturi_score1)
#   print(kasturi_lucchi_score1)
