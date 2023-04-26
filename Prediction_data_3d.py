import torch
import h5py
from torch.utils.data import Dataset
import numpy as np
import os
from torch_em.model import UNet3d
import matplotlib.pyplot as plt
from torch_em.util.prediction import predict_with_halo
from torch_em.util.prediction import predict_with_padding

sampling_strategy = 'worst_tiles'
n_samples = 50
label_key = "labels"

best_model_lucchi = "/scratch1/users/vvelaga/lab_work/checkpoints/s2d-em-mitos-kasthuri-3d-worst_tiles/best.pt"
kasthuri_prediction_root = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria/lucchi/"
kasthuri_prediction = ["lucchi_train-raw_Probabilities_3d.h5"]

def pred_model(rf_pred, best_model):
    state_dict = torch.load(best_model)
    model = UNet3d(in_channels=1, out_channels=2, final_activation="Sigmoid",
                    depth=4, initial_features=32)
    print('Something')
    model.load_state_dict(state_dict['model_state'])
    print('Something1')
    print(rf_pred.shape)
    #x = predict_with_padding(model, rf_pred,(16,16))
    #return x
    #rf_pred = np.transpose(rf_pred,(2,1,0))
    #print('RF_PRED : ', rf_pred.shape)
    with torch.no_grad():
       # enh_pred = []        
        enh_pred = predict_with_halo(rf_pred, model,["cpu"], block_shape =(64, 256, 256), halo = (16,16,16))#, disable_tqdm=True
    return enh_pred
        #for 
        # 
        # i in range(rf_pred.shape[0]):
         #   data = torch.from_numpy(np.expand_dims(np.expand_dims(rf_pred[i], axis=0), axis=0))             
          #  x1 = predict_with_halo(data, model,["cpu"], block_shape = (1,512,512), halo = (16,32,32))
            #enh_pred = np.transpose(enh_pred,(2,1,0)) 
            #x2 = model(x1)
           # enh_pred.append(x1)               
        
   # return enh_pred
       
    

#(75, 1553, 1334)
    #with torch.no_grad():
     #   enh_pred = []
      #  for i in range(rf_pred.shape[0]):
             # Resize input slice to fit model input size (e.g. 128 x 128 x 128)
          #
            #data = np.resize(rf_pred[i], (1024,1024,1024))

        #    preiction = predict_with_halo(rf_pred[i],model,["cpu"], (1, 512, 512), halo=(4,32,32))
           
         #   data = torch.from_numpy(np.expand_dims(np.expand_dims(preiction, axis=0), axis=0))
            
          #  x = model(data)
            

          #  enh_pred.append(x)
    

if __name__ == "__main__":

    with h5py.File(os.path.join(kasthuri_prediction_root, kasthuri_prediction[0])) as f:
        print(f.keys)
        rf_pred_lucchi = f["exported_data"][...,1]
    print('starting...')
    print(rf_pred_lucchi.shape)
    print("hii")
    pred_lucchi = pred_model(rf_pred_lucchi, best_model_lucchi)
    torch.save(pred_lucchi, 'lucchi_pred_kasturi_3d.pt')
    print('LUCCHI')

# rf_pred = kasturi
# rf_pred = kasturi
   
#(75, 1553, 1334)
## 
           #data = rf_pred[i:i+1, np.newaxis, ...]
            #x = model(torch.from_numpy(data))
            #enh_pred.append(x.numpy())

          #  data = torch.from_numpy(np.expand_dims(rf_pred[i], axis=(0, 1)))
           # data = np.resize(rf_pred[i],(1024,1024))
            #data = np.expand_dims(data, axis=(0,1))
            
          #  x = model(torch.from_numpy(data))
         #   x = model(torch.from_numpy(np.expand_dims(data, axis=(0, 1))))
            #x = model(torch.from_numpy(np.expand_dims(np.expand_dims(np.expand_dims(data,0),0),0)))
            #torch.from_numpy(np.expand_dims(data, axis=1))
          
          #  enh_pred.append(x)
    #enh_pred = np.squeeze(enh_pred, axis=0)