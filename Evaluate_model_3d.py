import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
import torch_em
# import DiceLoss
from torch_em.loss.dice import dice_score
# Test set = VNC
pred_kusturi = "/scratch1/users/vvelaga/lab_work/lucchi_pred_kasturi_3d.pt"

ground_truth_path = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria/lucchi/"
ground_truth_vnc = ['lucchi_train.h5']
ilastik_prediction = ["lucchi_train-raw_Probabilities_3d.h5"]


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
    print(gt_vnc.shape)

with h5py.File(os.path.join(ground_truth_path, ilastik_prediction[0])) as f:
    rf_pred = f["exported_data"][:]

def evaluation_pred(y_true,y_pred):
    pred_img = torch.load(y_pred)

    dice = []
   # pred_img = y_pred

    threshold = 0
    binarized = []
    for i in range(y_true.shape[0]):
        im = y_true[i]
        im[im > threshold] = 1
        im[im != 1] = 0
        binarized.append(im)
    pred_image = []
    for i in range(pred_img.shape[0]):
        pred_image.append(pred_img[i])
    


    for i in range(len(binarized)):
       # print(pred_img[i].shape)
        #print(binarized[i].shape)

        pred_img_resized = np.resize(pred_img[i], (binarized[i].shape[1],binarized[i].shape[2]))
        score = dice_score(torch.Tensor(binarized[i]), torch.Tensor(pred_img_resized),
                         channelwise=False)
        dice.append(score)
    return np.mean(dice)

if __name__ == "__main__":#kasthuri_pred_vnc_more_labels
  #  lucchi_score1 = evaluation_pred(gt_vnc, kasthuri_pred_lucchi_more_labels)  # 0.09787564
    lucchi_score2 = evaluation_pred(gt_vnc, pred_kusturi)  # 0.09787564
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
