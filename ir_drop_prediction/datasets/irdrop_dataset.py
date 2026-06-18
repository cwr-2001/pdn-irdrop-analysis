import os.path as osp
import copy
import numpy as np
from torchvision.transforms import Compose


class IRDropDataset(object):
    def __init__(self, ann_file, dataroot, pipeline=None, test_mode=False,
                 feature_channels=None, **kwargs):
        super().__init__()
        self.ann_file = ann_file
        self.dataroot = dataroot
        self.test_mode = test_mode
        if feature_channels is not None:
            self.feature_channels = [int(i) for i in feature_channels]
        else:
            self.feature_channels = None
        if pipeline:
            self.pipeline = Compose(pipeline)
        else:
            self.pipeline = None
        self.data_infos = self.load_annotations()

    def load_annotations(self):
        data_infos = []
        with open(self.ann_file, 'r') as fin:
            for line in fin:
                feature, label = line.strip().split(',')
                if self.dataroot is not None:
                    feature_path = osp.join(self.dataroot, feature)
                    label_path = osp.join(self.dataroot, label)
                data_infos.append(dict(feature_path=feature_path, label_path=label_path))
        return data_infos

    def prepare_data(self, idx):
        results = copy.deepcopy(self.data_infos[idx])
        results['feature'] = np.load(results['feature_path'])
        results['label'] = np.load(results['label_path'])
        results = self.pipeline(results) if self.pipeline else results

        feature = results['feature'].transpose(2, 0, 1).astype(np.float32)
        if self.feature_channels is not None:
            feature = feature[self.feature_channels]
        feature = np.expand_dims(feature, axis=0)
        label = results['label'].transpose(2, 0, 1).astype(np.float32).squeeze()
        return feature, label, results['label_path']

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        return self.prepare_data(idx)
