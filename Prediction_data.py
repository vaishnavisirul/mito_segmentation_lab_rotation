import torch
import h5py
from torch.utils.data import Dataset
import numpy as np
import os
from torch_em.model import UNet2d
import matplotlib.pyplot as plt
from torch_em.util.prediction import predict_with_halo

sampling_strategy = 'worst_tiles'
n_samples = 50
label_key = "labels"
vnc_prediction_root = "/scratch1/users/vvelaga/lab_work/torch-em-main/"
vnc_prediction = ["vnc_train-raw_Probabilities_few_labels_2d.h5"]
kasthuri_prediction_root = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria/kasthuri/"
kasthuri_prediction = ["kasthuri_train-raw_Probabilities.h5"]
lucchi_prediction_root = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria/lucchi/"
lucchi_prediction = ['lucchi_train-raw_Probabilities.h5']

best_model_kasturi = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-kasthuri-2d1-worst_tiles/best.pt"
best_model_lucchi = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-lucchi-2d1-worst_tiles/best.pt"
best_model_kasturi_lucchi = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-kasthuri_lucchi-2d1-worst_tiles/best.pt"
best_model_vnc = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-vnc-2d1-worst_tiles/best.pt"
best_model_vnc_lucchi = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-vnc_lucchi-2d1-worst_tiles/best.pt"
best_model_vnc_kasthuri = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-kasthuri_vnc-2d1-worst_tiles/best.pt"



# Test set = Vnc = DONE
# Test set = LUCCHI = DONE
#Test set = Kasturi = DONE

# this is necessary to run the 2d prediction for a 3d volume
def predict_2d(model, input_):
    # we get a 3d input with z-dimension of 1
    # to run prediction with it, we need to pass this to the model as a 2d image
    assert input_.shape[2] == 1
    pred = model(input_[:, :, 0])
    # and then we return it in the original shape (with a singleton z dimension)
    return pred[:, :, None]

def pred_model(rf_pred, best_model):
    state_dict = torch.load(best_model)
    model = UNet2d(in_channels=1, out_channels=2, final_activation="Sigmoid",
                    depth=4, initial_features=64)
    print('Something')
    model.load_state_dict(state_dict['model_state'])
    print('Something1')
    print(rf_pred.shape)
    enh_pred = []
    with torch.no_grad():
        enh_pred = predict_with_halo(rf_pred, model,["cuda"], block_shape =(1,512, 512), halo = (0,16,16), prediction_function=predict_2d)
    return enh_pred
     # for i in range(rf_pred.shape[0]):
      #        data = torch.from_numpy(np.expand_dims(rf_pred[i], axis=(0, 1)))
       #       data = np.resize(rf_pred[i],(1024,1024))

        #      x = model(torch.from_numpy(np.expand_dims(data, axis=(0, 1))))
         #     enh_pred.append(x)

    return enh_pred
    #enh_pred = []
    #with torch.no_grad():
     #  # enh_pred = []        
      #  enh_pred = predict_with_halo(rf_pred, model,["cpu"], block_shape =(1,512, 512), halo = (16,16,16))#, disable_tqdm=True
    #return enh_pred
   # with torch.no_grad():
    #    enh_pred = []
     #   for i in range(rf_pred.shape[0]):

       #     enh_pred = predict_with_halo(rf_pred[i], model,["cpu"], block_shape =(512, 512), halo = (32,32))#, disable_tqdm=True
    #return enh_pred
    
        #for i in range(rf_pred.shape[0]):
          #  data = predict_with_halo(rf_pred[i], model, ["cuda"], block_shape=  (512, 512), halo = (32,32))
            
        
        #enh_pred = []
   # for i in range(rf_pred.shape[0]):
    #    print(rf_pred.shape)
     #   
      #  print(i)
       # enh_pred = predict_with_halo(rf_pred[i], model, ["cuda"], block_shape=  (512, 512), halo = (32,32))

        
# rf_pred = kasturi

if __name__ == "__main__":
    #with h5py.File(os.path.join(vnc_prediction_root, vnc_prediction[0])) as f:
     #   rf_pred = f["exported_data"][...,0]
    # Lucchi ilastik prediction 
 #   with h5py.File(os.path.join(lucchi_prediction_root, lucchi_prediction[0])) as f:
  #      rf_pred_lucchi = f["exported_data"][...,1]
    # Kasturi ilastik prediction
   # with h5py.File(os.path.join(kasthuri_prediction_root, kasthuri_prediction[0])) as f:
    #    rf_pred_kasthuri = f["exported_data"][...,1]
    # VNC ilastik prediction
    with h5py.File(os.path.join(vnc_prediction_root, vnc_prediction[0])) as f:
        rf_pred_vnc = f["exported_data"][...,1]

    
    print('starting...')
   # print(rf_pred_lucchi.shape, 'Lucchi shape')
    print(rf_pred_vnc.shape, 'VNC shape')
   # print(rf_pred_kasthuri.shape, 'Kasthuri shape')
    #------------------------------------------------------------------------------------------------
    
   # pred_vnc = pred_model(rf_pred_lucchi, best_model_vnc)
   # torch.save(pred_vnc, 'kasturi_pred_vnc_more_labels.pt')
   # print('VNC ')

    #pred_kasturi = pred_model(rf_pred_lucchi, best_model_kasturi)
    #torch.save(pred_kasturi, 'lucchi_pred_kasturi_initial_labels_2d.pt')
    #print('KASTURI')
    #pred_lucchi = pred_model(rf_pred_kasthuri, best_model_lucchi)
    #torch.save(pred_lucchi, 'kasturi_pred_lucchi_initial_labels_2d.pt')
    #print('LUCCHI')
    #vnc_pred_kasturi = pred_model(rf_pred_vnc, best_model_kasturi)
    #torch.save(vnc_pred_kasturi, 'vnc_pred_kasturi_initial_labels_2d.pt')
   # print('LUCCHI')
    vnc_pred_lucchi = pred_model(rf_pred_vnc, best_model_lucchi)
    torch.save(vnc_pred_lucchi, 'vnc_pred_lucchi_ifew_labels_2d.pt')
    print('LUCCHI')
   # vnc_pred_kasturi_lucchi = pred_model(rf_pred_vnc, best_model_kasturi_lucchi)
    #torch.save(vnc_pred_kasturi_lucchi, 'vnc_pred_kasturi_lucchi_initial_labels_2d.pt')
    #print('LUCCHI')

   # pred_lucchi_vnc = pred_model(rf_pred_lucchi, best_model_lucchi_vnc)
    #torch.save(pred_lucchi_vnc, 'kasturi_pred_lucchi_vnc_more_labels.pt')
    #print('VNC_Lucchi')

'''
    pred_kusturi_lucchi = pred_model(rf_pred,best_model_kasturi_lucchi)
    torch.save(pred_kusturi_lucchi, 'VNC_pred_Kusturi_lucchi_more_labels.pt')
    print('KUSTURI LUCCHI ')
    pred_kusturi = pred_model(rf_pred,best_model_kasturi)
    torch.save(pred_kusturi, 'VNC_pred_Kusturi_more_labels.pt')
    print('KUSTURI')
    pred_lucchi = pred_model(rf_pred, best_model_lucchi)
    torch.save(pred_lucchi, 'VNC_pred_lucchi_more_labels.pt')
    print('LUCCHI')
'''