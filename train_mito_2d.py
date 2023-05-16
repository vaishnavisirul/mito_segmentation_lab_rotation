import os
from glob import glob
import torch
import torch_em
import torch_em.shallow2deep as shallow2deep
from torch_em.data.datasets.mitoem import _require_mitoem_sample
from torch_em.data.datasets.vnc import _get_vnc_data
from torch_em.data.datasets.lucchi import _require_lucchi_data
from torch_em.data.datasets.kasthuri import _require_kasthuri_data
from torch_em.data.datasets.uro_cell import _require_urocell_data
from torch_em.model import UNet2d
import pandas as pd
import numpy as np

DATA_ROOT = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/mito"
DATASETS = ["lucchi", "kasthuri", "vnc","mitoem","mitoem_rat"]
vnc_dataset = ['vnc']
kasthuri_dataset = ['kasthuri']
lucchi_dataset = ['lucchi']
mitoem_dataset = ['mitoem']
mitoem_rat_dataset = ['mitoem_rat']

#mitoem_human_dataset = ['mitoem']
#mitoem_rat_dataset = ['mitoem_rat']
#uro_cell_dataset= ['uro_cell']
#mitoem_dataset = ['mitoem']
#device_cpu = args.device
n_iterations = 10000# args.n_iterations
n_rfs = 50
batch_size = 1#15806456

sampling_strategy = 'worst_tiles'
n_threads = 32

def combined(split, data1, data2):
    data = np.concatenate([data1, data2])
    return data

def combined3(split, data1, data2, data3):
    data = np.concatenate([data1, data2, data3])
    return data

def require_ds(dataset):
    os.makedirs(DATA_ROOT, exist_ok=True)
    data_path = os.path.join(DATA_ROOT, dataset)

    
    if dataset == "vnc":
        _get_vnc_data(data_path, True)
        paths = [os.path.join(data_path, "vnc_train.h5")]
        raw_key, label_key = "raw", "labels/mitochondria"
        return paths, raw_key, label_key

    elif dataset == "mitoem":
        if not os.path.exists(data_path):
            #_require_mitoem_sample(data_path, sample="human", download=True)
            _require_mitoem_sample(data_path, sample="human", download=True)
        paths = [
          #  os.path.join(data_path, "human_train.n5")#,
            os.path.join(data_path, "human_train.n5"),
        ]
        assert all(os.path.exists(pp) for pp in paths)
        raw_key, label_key = "raw", "labels"
        return paths, raw_key, label_key
    
    elif dataset == "mitoem_rat":
        if not os.path.exists(data_path):
            #_require_mitoem_sample(data_path, sample="human", download=True)
            _require_mitoem_sample(data_path, sample="rat", download=True)
        paths = [
          #  os.path.join(data_path, "human_train.n5")#,
            os.path.join(data_path, "rat_train.n5"),
        ]
        assert all(os.path.exists(pp) for pp in paths)
        raw_key, label_key = "raw", "labels"
        return paths, raw_key, label_key
    
   # elif dataset == "mitoem":
    #    if not os.path.exists(data_path):
     #       _require_mitoem_sample(data_path, sample="rat", download=True)
      #  paths = [
      #         os.path.join(data_path, "rat_train.n5")
      #  ]
       # assert all(os.path.exists(pp) for pp in paths)
       # raw_key, label_key = "raw", "labels"
       # return paths, raw_key,label_key
    ## _require_mitoem_sample(data_path, sample="rat", download=True)

    elif dataset == "uro_cell":
        _require_urocell_data(data_path, True)
        paths = [os.path.join(data_path,'mito','instance')]
        raw_key= "raw"
        label_key = "labels/mito"
        return  paths, raw_key, label_key

    elif dataset == "lucchi":
        _require_lucchi_data(data_path, True)
        paths = [os.path.join(data_path, "lucchi_train.h5")]
        raw_key = "raw"
        label_key = "labels"
        return paths, raw_key, label_key

    elif dataset == "kasthuri":
        _require_kasthuri_data(data_path, True)
        paths = [os.path.join(data_path, "kasthuri_train.h5")]
        raw_key= "raw"
        label_key = "labels"
        return paths, raw_key, label_key

def require_rfs_ds(dataset, n_rfs, sampling_strategy):
    print('vehrfdhejdheur')
    out_folder = os.path.join(DATA_ROOT, f"rfs2d-{sampling_strategy}", dataset)
    os.makedirs(out_folder, exist_ok=True)
    if len(glob(os.path.join(out_folder, "*.pkl"))) == n_rfs:
        return

    patch_shape_min = [1, 128, 128]
    patch_shape_max = [1, 256, 256]

    raw_transform = torch_em.transform.raw.normalize
    label_transform = shallow2deep.ForegroundTransform(ndim=2)

    paths, raw_key, label_key = require_ds(dataset)
    print('done')

    if sampling_strategy == "vanilla":
        shallow2deep.prepare_shallow2deep(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=args.n_threads,
            output_folder=out_folder, ndim=2,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True,
        )
    else:
       # shallow2deep.prepare_shallow2deep(
        #    raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
         #   patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
          #  n_forests=n_rfs, n_threads=args.n_threads,
           # output_folder=out_folder, ndim=2,
          #  raw_transform=raw_transform, label_transform=label_transform,
           # is_seg_dataset=True,
        #)
        shallow2deep.prepare_shallow2deep_advanced(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=n_threads,
            forests_per_stage=25, sample_fraction_per_stage=0.10,
            output_folder=out_folder, ndim=2,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampling_strategy=sampling_strategy,
        )
def normalize_datasets(datasets):
    wrong_ds = list(set(datasets) - set(DATASETS))
    if wrong_ds:
        raise ValueError(f"Unkown datasets: {wrong_ds}. Only {DATASETS} are supported")
    datasets = list(sorted(datasets))
    return datasets


def get_ds(file_pattern, rf_pattern, n_samples, label_key):
    raw_transform = torch_em.transform.raw.normalize
    label_transform = torch_em.transform.BoundaryTransform(ndim=2, add_binary_target=True)
    patch_shape = (1, 512, 512)
    paths = glob(file_pattern)
    paths.sort()
    print('path', file_pattern)
    assert len(paths) > 0

    rf_paths = glob(rf_pattern)
    rf_paths.sort()
    assert len(rf_paths) > 0
    raw_key = "raw"
    return shallow2deep.shallow2deep_dataset.get_shallow2deep_dataset(paths, raw_key, paths, label_key, rf_paths,
        patch_shape=patch_shape,
        raw_transform=raw_transform,
        label_transform=label_transform,
        n_samples=n_samples, ndim=2,
    )

def get_loader(split, dataset_names):
    datasets = []

    n_samples = 500 if split == "train" else 25
    if "lucchi" in dataset_names:
        ds_name = "lucchi"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels"))

    if "mitoem" in dataset_names:

        ds_name = "mitoem"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.n5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels"))

    if "mitoem_rat" in dataset_names:

        ds_name = "mitoem_rat"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.n5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels"))
    
    #if "mitoem" in dataset_names:
     #   ds_name = "mitoem_rat"
      #  file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.n5")
       # rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{args.sampling_strategy}", ds_name, "*.pkl")
        #datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels"))

    if "uro_cell" in dataset_names:
        ds_name = "uro_cell"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels/mito"))

    if "vnc" in dataset_names and split == "train":
        ds_name = "vnc"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels/mitochondria"))

    if "kasthuri" in dataset_names :
        ds_name = "kasthuri"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels"))

    ds = torch_em.data.concat_dataset.ConcatDataset(*datasets) if len(datasets) > 1 else datasets[0]

    loader = torch.utils.data.DataLoader(
        ds, shuffle=True, batch_size=batch_size, num_workers=12# num_workers = 12
    )
    loader.shuffle = True
    return loader

def require_rfs(datasets, n_rfs, sampling_strategy):
    for ds in datasets:
        require_rfs_ds(ds, n_rfs, sampling_strategy)

def train_shallow2deep(args):
    datasets_vnc = normalize_datasets(vnc_dataset)
    datasets_kasthuri = normalize_datasets(kasthuri_dataset)
    print(datasets_kasthuri)
    datasets_lucchi = normalize_datasets(lucchi_dataset)
    datasets_mitoem = normalize_datasets(mitoem_dataset)
    dataset_mitoem_rat = normalize_datasets(mitoem_rat_dataset)
    #datasets_uro_cell = normalize_datasets(uro_cell_dataset)
   # datasets_mitoem_human = normalize_datasets(mitoem_human_dataset)
    #datasets_mitoem_rat = normalize_datasets(mitoem_rat_dataset)
    combined_lucchi_kasturi_dataset = combined("train",datasets_kasthuri, datasets_lucchi)
    combined_vnc_kasturi_dataset = combined("train", datasets_kasthuri, datasets_vnc)
    combined_lucchi_vnc_dataset = combined("train", datasets_vnc, datasets_lucchi)

    combined_human_vnc_dataset = combined("train", datasets_mitoem, datasets_vnc)

    combined_human_lucchi_dataset = combined("train", datasets_mitoem, datasets_lucchi)#15796958/15796951
    combined_human_kasthuri_dataset = combined("train", datasets_mitoem, datasets_kasthuri)#15796956/15797949
    combined_rat_kasthuri_dataset = combined("train", dataset_mitoem_rat, datasets_kasthuri)#15796955
    combined_rat_lucchi_dataset = combined("train", dataset_mitoem_rat, datasets_lucchi)#15796954
    combined_rat_vnc_dataset = combined("train", dataset_mitoem_rat, datasets_vnc)#15796950
    combined_rat_human_dataset = combined("train", dataset_mitoem_rat, datasets_mitoem)#15796951/15796950

   # model = UNet2d(in_channels=1, out_channels=2, final_activation="Sigmoid",
    #               depth=4, initial_features=64)
    #name = f"s2d-em-mitos-{'_'.join(datasets_mitoem_human)}-2d1-{sampling_strategy}"
    #require_rfs(datasets_mitoem_human, n_rfs, sampling_strategy)
        
    #train_loader = get_loader("train", datasets_mitoem_human)
    #val_loader = get_loader("train", datasets_mitoem_human)# arg parameter
    #trainer = torch_em.default_segmentation_trainer(name, model, train_loader, val_loader, learning_rate=1.0e-4,
    #device= args.device, log_image_interval=50, compile_model=False)
    #trainer.fit(n_iterations)
    model = UNet2d(in_channels=1, out_channels=2, final_activation="Sigmoid",
                   depth=4, initial_features=64)
   
    name = f"s2d-em-mitos-{'_'.join(combined_rat_kasthuri_dataset)}-2d1-{sampling_strategy}"
    require_rfs(combined_rat_kasthuri_dataset, n_rfs, sampling_strategy)        
    train_loader = get_loader("train", combined_rat_kasthuri_dataset)
    val_loader = get_loader("train", combined_rat_kasthuri_dataset)# arg parameter
    trainer = torch_em.default_segmentation_trainer(
        name, model, train_loader, val_loader, learning_rate=1.0e-4,
        device= args.device, log_image_interval=50, compile_model=False
    )
    trainer.fit(n_iterations)
    print('combined_rat_kasthuri_dataset')

# combined_rat_human_dataset : 15793668
# combined_rat_vnc_dataset : 15793671
# combined_rat_lucchi_dataset: 15793672
# combined_rat_kasthuri_dataset: 15793674
# combined_human_kasthuri_dataset: 15793678
# combined_human_lucchi_dataset: 15793681/15794226

####################################################
# mitoem_human and Kasturi
# mitoem_human and Lucchi
# mitoem_rat and Kasturi
# mitoem_rat and Lucchi
# mitoem_rat and VNC
# mitoem_rat and mitoem_human
#############################################################
# 15603012 - VNC
# 15603013 - vnc-lucchi
# 15603015 - vnc-kasturi

# 15782754- mitoem-human done
# 15782904 - mitoem-rat
# 15783089/15791405- combined_human_kasthuri_dataset
# 15783091/15791398 -combined_human_lucchi_dataset
# 15782971 - combined_human_vnc_dataset
# rat- 15793196(train, val)

############################
# TODO
# human-rat-todo
#human-vnc
#human-lucchi
#human-kasturi
# rat- vnc-todo
#rat-lucchi-todo
#rat-kasturi-todo
    #datasets_with_vnc = [datasets_vnc, combined_vnc_kasturi_dataset,combined_lucchi_vnc_dataset]
    #for i in datasets_with_vnc:
        #name = f"s2d-em-mitos-{'_'.join(i)}-2d1-{sampling_strategy}"
        #require_rfs(i, n_rfs, sampling_strategy)        
        #train_loader = get_loader("train", i)
        #val_loader = get_loader("train", i)# arg parameter
        #trainer = torch_em.default_segmentation_trainer(
        #name, model, train_loader, val_loader, learning_rate=1.0e-4,
        #device= args.device, log_image_interval=50, compile_model=False
   # )
        #trainer.fit(n_iterations)
        #print(2)
    #
    #for j in datasets_with_vnc:

     #   name = f"s2d-em-mitos-{'_'.join(j)}-2d1-{sampling_strategy}"
      #  require_rfs(j, n_rfs, sampling_strategy)

       # model = UNet2d(in_channels=1, out_channels=2, final_activation="Sigmoid",
        #            depth=4, initial_features=64)
       # train_loader = get_loader("train", j)
       # val_loader = get_loader("train", j)# arg parameter



    #combined_kasturi_uro = combined("train", datasets_kasthuri, datasets_uro_cell)
    #combined_lucchi_uro = combined("train", datasets_lucchi, datasets_uro_cell)

   # combined_kasturi_lucchi_uro = combined3("train", datasets_kasthuri, datasets_uro_cell, datasets_lucchi)
   
    

    

# Kasturi = done
#Lucchi = done
# Kasturi-Lucchi = done
#VNC = done
# Kasturi_VNC-- done
# Lucchi_VNC-- done
#mitoem --


#######################################################
#Uro_cell =
#Kasturo-Uro
#Lucchi-Uro
# Kasturi-Lucchi-UrO

def check(train=True, val=True, n_images=2):
    from torch_em.util.debug import check_loader
    datasets = normalize_datasets(vnc_dataset)
    if train:
        print("Check train loader")
        loader = get_loader("train", datasets)
        check_loader(loader, n_images)
    if val:
        print("Check val loader")
        loader = get_loader("test", datasets)
        check_loader(loader, n_images)


if __name__ == "__main__":
    parser = torch_em.util.parser_helper(require_input=False, default_batch_size=4)
    parser.add_argument("--datasets", "-d", nargs="+", default=DATASETS)
    parser.add_argument("--n_rfs", type=int, default=500)
    parser.add_argument("--n_threads", type=int, default=32)
    parser.add_argument("--sampling_strategy", "-s", default="worst_tiles")
    args = parser.parse_args()
    if args.check:
        check(args, n_images=5, val=False)
    else:
        train_shallow2deep(args)