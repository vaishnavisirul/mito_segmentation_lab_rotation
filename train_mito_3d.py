import os
from glob import glob
import torch
import torch_em
import torch_em.shallow2deep as shallow2deep
from torch_em.model import UNet3d
from torch_em.data.datasets.lucchi import _require_lucchi_data
from torch_em.data.datasets.kasthuri import _require_kasthuri_data
from torch_em.data.datasets.vnc import _get_vnc_data
from torch_em.data.datasets.mitoem import _require_mitoem_sample
import numpy as np

DATA_ROOT = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria"
DATASETS = ["lucchi"]#, "lucchi","vnc"
n_rfs = 50

def normalize_datasets(datasets):
    wrong_ds = list(set(datasets) - set(DATASETS))
    if wrong_ds:
        raise ValueError(f"Unkown datasets: {wrong_ds}. Only {DATASETS} are supported")
    datasets = list(sorted(datasets))
    return datasets


def require_ds(dataset):
    os.makedirs(DATA_ROOT, exist_ok=True)
    data_path = os.path.join(DATA_ROOT, dataset)
    if dataset == "kasthuri":
        _require_kasthuri_data(data_path, download=True)
        paths = [
            os.path.join(data_path, "kasthuri_train.h5"),
        ]
        assert all(os.path.exists(pp) for pp in paths), f"{paths}"
        raw_key, label_key = "raw", "labels"
    elif dataset == "lucchi":
        _require_lucchi_data(data_path, download=True)
        paths = [
            os.path.join(data_path, "lucchi_train.h5"),
        ]
        assert all(os.path.exists(pp) for pp in paths), f"{paths}"
        raw_key, label_key = "raw", "labels"
    return paths, raw_key, label_key


def require_rfs_ds(dataset, n_rfs, sampling_strategy):
    out_folder = os.path.join(DATA_ROOT, f"rfs3d-{sampling_strategy}", dataset)
    os.makedirs(out_folder, exist_ok=True)
    if len(glob(os.path.join(out_folder, "*.pkl"))) == n_rfs:
        return

    patch_shape_min = [64,64,64]
    patch_shape_max = [96, 128, 128]

    raw_transform = torch_em.transform.raw.normalize
    label_transform = shallow2deep.ForegroundTransform(ndim=3)

    if dataset == "kasthuri":
        sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=0.05, background_id=[-1, 0])
    else:
        sampler = None

    paths, raw_key, label_key = require_ds(dataset)
    if sampling_strategy == "vanilla":
        shallow2deep.prepare_shallow2deep(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=args.n_threads,
            output_folder=out_folder, ndim=3,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampler=sampler
        )
    else:
        sampling_kwargs = {}
        if sampling_strategy == "worst_tiles":
            sampling_kwargs["tile_shape"] = [16, 16, 16]
        shallow2deep.prepare_shallow2deep_advanced(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=args.n_threads,
            forests_per_stage=25, sample_fraction_per_stage=0.05,
            output_folder=out_folder, ndim=3,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampling_strategy=sampling_strategy,
            sampler=sampler, sampling_kwargs=sampling_kwargs,
        )


def require_rfs(datasets, n_rfs, sampling_strategy):
    for ds in datasets:
        require_rfs_ds(ds, n_rfs, sampling_strategy)


def get_ds(file_pattern, rf_pattern, n_samples, label_key="labels", with_ignore=False):
    raw_transform = torch_em.transform.raw.normalize
    label_transform = torch_em.transform.BoundaryTransform(ndim=3, add_binary_target=True)
    if with_ignore:
        sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=0.05, background_id=[-1, 0])
    else:
        sampler = None
    patch_shape = (16,192,192)#(64, 256, 256)#(24,192,192)###(64, 256, 256)# (32,192,192)
    paths = glob(file_pattern)
    paths.sort()
    assert len(paths) > 0
    rf_paths = glob(rf_pattern)
    rf_paths.sort()
    assert len(rf_paths) > 0
    raw_key = "raw"
    return shallow2deep.shallow2deep_dataset.get_shallow2deep_dataset(
        paths, raw_key, paths, label_key, rf_paths,
        patch_shape=patch_shape,
        raw_transform=raw_transform,
        label_transform=label_transform,
        n_samples=n_samples, ndim=3,
        sampler=sampler,
    )


def get_loader(args, split, dataset_names):
    datasets = []
    n_samples = 500 if split == "train" else 25
    if "kasthuri" in dataset_names:
        ds_name = "kasthuri"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, with_ignore=True))
    if "lucchi" in dataset_names:
        ds_name = "lucchi"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples))
    ds = torch_em.data.concat_dataset.ConcatDataset(*datasets) if len(datasets) > 1 else datasets[0]
    loader = torch.utils.data.DataLoader(
        ds, shuffle=True, batch_size=args.batch_size, num_workers=12
    )
    loader.shuffle = True
    return loader


def train_shallow2deep(args):
    datasets = normalize_datasets(args.datasets)
    name = f"s2d-em-mitos-{'_'.join(datasets)}-3d-{args.sampling_strategy}"
    require_rfs(datasets, n_rfs, args.sampling_strategy)

    model = UNet3d(in_channels=1, out_channels=2, final_activation="Sigmoid",
                   depth=4, initial_features=32)

    train_loader = get_loader(args, "train", datasets)
    val_loader = get_loader(args, "val", datasets)
    loss = torch_em.loss.DiceLoss()
    if "kasthuri" in datasets:
        loss = torch_em.loss.wrapper.LossWrapper(
            loss, torch_em.loss.wrapper.MaskIgnoreLabel(masking_method="multiply")
        )

    trainer = torch_em.default_segmentation_trainer(
        name, model, train_loader, val_loader, learning_rate=1.0e-4,
        loss=loss, device=args.device, log_image_interval=50, compile_model = False
    )
    trainer.fit(args.n_iterations)


def check(args, train=True, val=True, n_images=2):
    from torch_em.util.debug import check_loader
    datasets = normalize_datasets(args.datasets)
    if train:
        print("Check train loader")
        loader = get_loader(args, "train", datasets)
        check_loader(loader, n_images)
    if val:
        print("Check val loader")
        loader = get_loader(args, "val", datasets)
        check_loader(loader, n_images)


if __name__ == "__main__":
    parser = torch_em.util.parser_helper(require_input=False)
    parser.add_argument("--datasets", "-d", nargs="+", default=DATASETS)
    parser.add_argument("--n_rfs", type=int, default=500)
    parser.add_argument("--n_threads", type=int, default=32)
    parser.add_argument("--sampling_strategy", "-s", default="worst_tiles")
    args = parser.parse_args()
    if args.check:
        check(args, n_images=5, val=False)
    else:
        train_shallow2deep(args)
'''

DATA_ROOT = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria"
DATASETS = ["lucchi"]#, "lucchi","vnc"
kasthuri_dataset = ['kasthuri']
lucchi_dataset = ['lucchi']
mitoem_human_dataset = ['mitoem']
mitoem_rat_dataset = ['mitoem_rat']
#uro_cell_dataset= ['uro_cell']
#mitoem_dataset = ['mitoem']
#device_cpu = args.device
n_iterations = 10000# args.n_iterations
n_rfs = 50
batch_size = 1
sampling_strategy = 'worst_tiles'
n_threads = 32
#DATA_ROOT = "/scratch/pape/s2d-mitochondria"
#DATA_ROOT = "C:/Users/PC/PycharmProjects/pythonProject1/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria"
#DATASETS = ["lucchi"]#, "lucchi","vnc"
n_rfs = 50

def combined(split, data1, data2):
    data = np.concatenate([data1, data2])
    return data

def combined3(split, data1, data2, data3):
    data = np.concatenate([data1, data2, data3])
    return data

def normalize_datasets(datasets):
    wrong_ds = list(set(datasets) - set(DATASETS))
    if wrong_ds:
        raise ValueError(f"Unkown datasets: {wrong_ds}. Only {DATASETS} are supported")
    datasets = list(sorted(datasets))
    return datasets

def require_ds(dataset):
    os.makedirs(DATA_ROOT, exist_ok=True)
    data_path = os.path.join(DATA_ROOT, dataset)
    if dataset == "kasthuri":
        _require_kasthuri_data(data_path, download=True)
        paths = [
            os.path.join(data_path, "kasthuri_train.h5"),
        ]
        assert all(os.path.exists(pp) for pp in paths), f"{paths}"
        raw_key, label_key = "raw", "labels"
    elif dataset == "vnc":
        _get_vnc_data(data_path, True)
        paths = [os.path.join(data_path, "vnc_train.h5")]
        raw_key, label_key = "raw", "labels/mitochondria"
        return paths, raw_key, label_key
    
    elif dataset == "mitoem":
        if not os.path.exists(data_path):
            _require_mitoem_sample(data_path, sample="human", download=True)
            _require_mitoem_sample(data_path, sample="rat", download=True)
        paths = [
            os.path.join(data_path, "human_train.n5"),
            os.path.join(data_path, "rat_train.n5"),
        ]
        assert all(os.path.exists(pp) for pp in paths)
        raw_key, label_key = "raw", "labels"
        return paths, raw_key, label_key
    
    elif dataset == "lucchi":
        _require_lucchi_data(data_path, download=True)
        paths = [
            os.path.join(data_path, "lucchi_train.h5"),
        ]
        assert all(os.path.exists(pp) for pp in paths), f"{paths}"
        raw_key, label_key = "raw", "labels"
    return paths, raw_key, label_key

def require_rfs_ds(dataset, n_rfs, sampling_strategy):
    out_folder = os.path.join(DATA_ROOT, f"rfs3d-{sampling_strategy}", dataset)
    os.makedirs(out_folder, exist_ok=True)
    if len(glob(os.path.join(out_folder, "*.pkl"))) == n_rfs:
        return

    patch_shape_min = [64, 64, 64]
    patch_shape_max = [96, 128, 128]

    raw_transform = torch_em.transform.raw.normalize
    label_transform = shallow2deep.ForegroundTransform(ndim=3)

    if dataset == "kasthuri":
        sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=0.05, background_id=[-1, 0])
    else:
        sampler = None

    paths, raw_key, label_key = require_ds(dataset)
    if sampling_strategy == "vanilla":
        shallow2deep.prepare_shallow2deep(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=args.n_threads,
            output_folder=out_folder, ndim=3,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampler=sampler
        )
    else:
        sampling_kwargs = {}
        if sampling_strategy == "worst_tiles":
            sampling_kwargs["tile_shape"] = [16, 16, 16]
        shallow2deep.prepare_shallow2deep_advanced(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=args.n_threads,
            forests_per_stage=25, sample_fraction_per_stage=0.05,
            output_folder=out_folder, ndim=3,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampling_strategy=sampling_strategy,
            sampler=sampler, sampling_kwargs=sampling_kwargs,
        )


def require_rfs(datasets, n_rfs, sampling_strategy):
    for ds in datasets:
        require_rfs_ds(ds, n_rfs, sampling_strategy)


def get_ds(file_pattern, rf_pattern, n_samples, label_key="labels", with_ignore=False):
    raw_transform = torch_em.transform.raw.normalize
    label_transform = torch_em.transform.BoundaryTransform(ndim=3, add_binary_target=True)
    if with_ignore:
        sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=0.05, background_id=[-1, 0])
    else:
        sampler = None
    patch_shape = (16,192,192) #(64, 256, 256)
    paths = glob(file_pattern)
    paths.sort()
    assert len(paths) > 0
    rf_paths = glob(rf_pattern)
    rf_paths.sort()
    assert len(rf_paths) > 0
    raw_key = "raw"
    return shallow2deep.shallow2deep_dataset.get_shallow2deep_dataset(
        paths, raw_key, paths, label_key, rf_paths,
        patch_shape=patch_shape,
        raw_transform=raw_transform,
        label_transform=label_transform,
        n_samples=n_samples, ndim=3,
        sampler=sampler,
    )


def get_loader(args, split, dataset_names):
    datasets = []
    n_samples = 500 if split == "train" else 25
    if "kasthuri" in dataset_names:
        ds_name = "kasthuri"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, with_ignore=True))
    if "lucchi" in dataset_names:
        ds_name = "lucchi"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples))

    if "mitoem" in dataset_names:
        ds_name = "mitoem"
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split}.n5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs2d-{args.sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, label_key="labels"))
    
    ds = torch_em.data.concat_dataset.ConcatDataset(*datasets) if len(datasets) > 1 else datasets[0]
    loader = torch.utils.data.DataLoader(
        ds, shuffle=True, batch_size=1, num_workers=8
    )
    loader.shuffle = True
    return loader

# Training Lucchi 
def train_shallow2deep(args):
    datasets = normalize_datasets(args.datasets)
    #kasthuri_datasets = normalize_datasets(kasthuri_dataset)

    name = f"s2d-em-mitos-{'_'.join(datasets)}-3d2-{args.sampling_strategy}"
    require_rfs(datasets, n_rfs, args.sampling_strategy)

    model = UNet3d(in_channels=1, out_channels=2, final_activation="Sigmoid",
                   depth=4, initial_features=32)

    train_loader = get_loader(args, "train", datasets)
    val_loader = get_loader(args, "test", datasets)
    loss = torch_em.loss.DiceLoss()
    if "kasthuri" in datasets:
        loss = torch_em.loss.wrapper.LossWrapper(
    loss, torch_em.loss.wrapper.MaskIgnoreLabel(masking_method="multiply")
  )

    trainer = torch_em.default_segmentation_trainer(
        name, model, train_loader, val_loader, learning_rate=1.0e-4,
        loss=loss, device= args.device, log_image_interval=50 , compile_model = False#args.device
    )
    trainer.fit(args.n_iterations)#



def check(args, train=True, val=True, n_images=2):
    from torch_em.util.debug import check_loader
    datasets = normalize_datasets(args.datasets)
    if train:
        print("Check train loader")
        loader = get_loader(args, "train", datasets)
        check_loader(loader, n_images)
    if val:
        print("Check val loader")
        loader = get_loader(args, "val", datasets)
        check_loader(loader, n_images)


if __name__ == "__main__":
    parser = torch_em.util.parser_helper(require_input=False)
    parser.add_argument("--datasets", "-d", nargs="+", default=DATASETS)
    parser.add_argument("--n_rfs", type=int, default=500)
    parser.add_argument("--n_threads", type=int, default=32)
    parser.add_argument("--sampling_strategy", "-s", default="worst_tiles")
    args = parser.parse_args()
    if args.check:
        check(args, n_images=5, val=False)
    else:
        train_shallow2deep(args)
'''
'''
#DATA_ROOT = "/scratch/pape/s2d-mitochondria"
DATA_ROOT = "/scratch1/users/vvelaga/lab_work/torch-em-main/data/vvelaga/s2d-mitochondria"
DATASETS = ["kasthuri", "lucchi","vnc"]
vnc_dataset = ["vnc"]
lucchi_dataset = ["lucchi"]
kasturi_dataset = ["kasthuri"]

device_cpu = 'cpu'# args.device
n_iterations = 100# args.n_iterations
n_rfs = 50
batch_size = 1
sampling_strategy = 'worst_tiles'
n_threads = 32

def normalize_datasets(datasets):
    wrong_ds = list(set(datasets) - set(DATASETS))
    if wrong_ds:
        raise ValueError(f"Unkown datasets: {wrong_ds}. Only {DATASETS} are supported")
    datasets = list(sorted(datasets))
    return datasets


def require_ds(dataset):
    os.makedirs(DATA_ROOT, exist_ok=True)
    data_path = os.path.join(DATA_ROOT, dataset)
    if dataset == "kasthuri":
        _require_kasthuri_data(data_path, download=True)
        paths = [
            os.path.join(data_path, "kasthuri_train.h5"),
        ]
        assert all(os.path.exists(pp) for pp in paths), f"{paths}"
        raw_key, label_key = "raw", "labels"
    elif dataset == "vnc":
        _get_vnc_data(data_path, True)
        paths = [os.path.join(data_path, "vnc_train.h5")]
        raw_key, label_key = "raw", "labels/mitochondria"
        return paths, raw_key, label_key
    elif dataset == "lucchi":
        _require_lucchi_data(data_path, download=True)
        paths = [
            os.path.join(data_path, "lucchi_train.h5"),
        ]
        assert all(os.path.exists(pp) for pp in paths), f"{paths}"
        raw_key, label_key = "raw", "labels"
    return paths, raw_key, label_key

def require_rfs_ds(dataset, n_rfs, sampling_strategy):
    print('vehrfdhejdheur')
    out_folder = os.path.join(DATA_ROOT, f"rfs3d-{sampling_strategy}", dataset)
    os.makedirs(out_folder, exist_ok=True)
    if len(glob(os.path.join(out_folder, "*.pkl"))) == n_rfs:
        return

    patch_shape_min = [64, 64, 64]
    patch_shape_max = [96, 128, 128]

    raw_transform = torch_em.transform.raw.normalize
    label_transform = shallow2deep.ForegroundTransform(ndim=3)

    if dataset == "kasthuri":
        sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=0.05, background_id=[-1, 0])
    else:
        sampler = None

    paths, raw_key, label_key = require_ds(dataset)
    print("DONE")
    if sampling_strategy == "vanilla":
        shallow2deep.prepare_shallow2deep(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=n_threads,
            output_folder=out_folder, ndim=3,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampler=sampler
        )
    else:
        sampling_kwargs = {}
        if sampling_strategy == "worst_tiles":
            sampling_kwargs["tile_shape"] = [16, 16, 16]
            shallow2deep.prepare_shallow2deep(
            raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
            patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
            n_forests=n_rfs, n_threads=n_threads,
            output_folder=out_folder, ndim=3,
            raw_transform=raw_transform, label_transform=label_transform,
            is_seg_dataset=True, sampler=sampler
        )
     #   shallow2deep.prepare_shallow2deep_advanced(
      #      raw_paths=paths, raw_key=raw_key, label_paths=paths, label_key=label_key,
       #     patch_shape_min=patch_shape_min, patch_shape_max=patch_shape_max,
        #    n_forests=args.n_rfs, n_threads=args.n_threads,
         #   forests_per_stage=25, sample_fraction_per_stage=0.05,
          #  output_folder=out_folder, ndim=3,
          #  raw_transform=raw_transform, label_transform=label_transform,
          #  is_seg_dataset=True, sampling_strategy=sampling_strategy,
          #  sampler=sampler, sampling_kwargs=sampling_kwargs,
        #)


def require_rfs(datasets, n_rfs, sampling_strategy):
    for ds in datasets:
        require_rfs_ds(ds, n_rfs, sampling_strategy)


def get_ds(file_pattern, rf_pattern, n_samples, label_key="labels", with_ignore=False):
    raw_transform = torch_em.transform.raw.normalize
    label_transform = torch_em.transform.BoundaryTransform(ndim=3, add_binary_target=True)
    if with_ignore:
        sampler = torch_em.data.sampler.MinForegroundSampler(min_fraction=0.05, background_id=[-1, 0])
    else:
        sampler = None
    patch_shape = (64, 256, 256)
    paths = glob(file_pattern)
    paths.sort()
    assert len(paths) > 0
    rf_paths = glob(rf_pattern)
    rf_paths.sort()
    assert len(rf_paths) > 0
    raw_key = "raw"
    return shallow2deep.shallow2deep_dataset.get_shallow2deep_dataset(
        paths, raw_key, paths, label_key, rf_paths,
        patch_shape=patch_shape,
        raw_transform=raw_transform,
        label_transform=label_transform,
        n_samples=n_samples, ndim=3,
        sampler=sampler,
    )


def get_loader(split, dataset_names):
    datasets = []
    n_samples = 500 if split == "train" else 25
    if "kasthuri" in dataset_names:
        ds_name = "kasthuri"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples, with_ignore=True))
    if "lucchi" in dataset_names:
        ds_name = "lucchi"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples))
    if "vnc" in dataset_names:
        ds_name = "vnc"
        # we need to use the test split here, because val is too small in z
        split_ = "test" if split == "val" else split
        file_pattern = os.path.join(DATA_ROOT, ds_name, f"*_{split_}.h5")
        rf_pattern = os.path.join(DATA_ROOT, f"rfs3d-{sampling_strategy}", ds_name, "*.pkl")
        datasets.append(get_ds(file_pattern, rf_pattern, n_samples))

    ds = torch_em.data.concat_dataset.ConcatDataset(*datasets) if len(datasets) > 1 else datasets[0]
    loader = torch.utils.data.DataLoader(
        ds, shuffle=True, batch_size=batch_size, num_workers=12
    )
    loader.shuffle = True
    return loader


def train_shallow3deep():
  #  datasets = normalize_datasets(args.datasets)
    datasets_lucchi = normalize_datasets(lucchi_dataset)
    datasets_kasturi = normalize_datasets(kasturi_dataset)

    datasets_vnc = normalize_datasets(vnc_dataset)
    print(datasets_vnc , "VNC")

    name = f"s2d-em-mitos-{'_'.join(datasets_vnc)}-3d-{sampling_strategy}"
    require_rfs(datasets_vnc, n_rfs, sampling_strategy)

    model = UNet3d(in_channels=1, out_channels=2, final_activation="Sigmoid",
                   depth=4, initial_features=32)

    train_loader = get_loader("train", vnc_dataset)
    val_loader = get_loader("train", vnc_dataset)# arg parameter
    loss = torch_em.loss.DiceLoss()
    if "kasthuri" in datasets_kasturi:# datasets
        loss = torch_em.loss.wrapper.LossWrapper(
            loss, torch_em.loss.wrapper.MaskIgnoreLabel()
        )

    trainer = torch_em.default_segmentation_trainer(
        name, model, train_loader, val_loader, learning_rate=1.0e-4,
        loss=loss, device=device_cpu, log_image_interval=50
    )
    trainer.fit(n_iterations)
# VNC : 3d training  -> 
#     
def check(train=True, val=True, n_images=2):
    from torch_em.util.debug import check_loader
    datasets = normalize_datasets(vnc_dataset)
    if train:
        print("Check train loader")
        loader = get_loader("train", datasets)
        check_loader(loader, n_images)
    if val:
        print("Check val loader")
        loader = get_loader("val", datasets)
        check_loader(loader, n_images)


if __name__ == "__main__":
    parser = torch_em.util.parser_helper(require_input=False)
    parser.add_argument("--datasets", "-d", nargs="+", default=DATASETS)
    parser.add_argument("--n_rfs", type=int, default=500)
    parser.add_argument("--n_threads", type=int, default=32)
    parser.add_argument("--sampling_strategy", "-s", default="worst_tiles")
    args = parser.parse_args()
    if args.check:
        check(n_images=5, val=False)
    else:
        train_shallow3deep()

'''