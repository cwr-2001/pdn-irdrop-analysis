"""Pack decompressed CircuitNet features into IR-Drop training directories.

Each --task writes ``<save_path>/<task>/{feature,label}/`` with 256×256 .npy
tiles ready for IRDropDataset.

Supported tasks: IR_drop, IR_Drop_m1_m8, IR_Drop_m1_m6, IR_Drop_m1_tm2,
IR_Drop_m6_tm2, M1_M8.
"""
import os
import argparse
import numpy as np
import cv2
from scipy import ndimage
from multiprocessing import Process

IR_DROP_TASKS = (
    'IR_drop', 'IR_Drop_m1_m8', 'IR_Drop_m1_m6', 'IR_Drop_m1_tm2',
    'IR_Drop_m6_tm2', 'M1_M8',
)


def get_sub_path(path):
    sub_path = []
    if isinstance(path, list):
        for p in path:
            if os.path.isdir(p):
                for file in os.listdir(p):
                    sub_path.append(os.path.join(p, file))
            else:
                continue
    else:
        for file in os.listdir(path):
            sub_path.append(os.path.join(path, file))
    return sub_path

def resize(input):
    dimension = input.shape
    result = ndimage.zoom(input, (256 / dimension[0], 256 / dimension[1]), order=3)
    return result

def resize_cv2(input):
    output = cv2.resize(input, (256, 256), interpolation = cv2.INTER_AREA)
    return output

def resize_mask_cv2(input):
    output = cv2.resize(input, (256, 256), interpolation=cv2.INTER_NEAREST)
    return output

def std(input):
    if input.max() == 0:
        return input
    else:
        result = (input-input.min()) / (input.max()-input.min())
        return result

def save_npy(out_list, save_path, name):
    output = np.array(out_list)
    output = np.transpose(output, (1, 2, 0))
    np.save(os.path.join(save_path, name), output)

def build_layout_feature(cell_density_map, macro_region_map):
    macro_mask = (macro_region_map > 0).astype(np.float32)
    layout = cell_density_map * (1.0 - macro_mask)
    return std(layout)

def divide_list(list, n):
    for i in range(0, len(list), n):
        yield list[i:i + n]

def pack_data(args, name_list, read_feature_list, read_label_list, save_path):
    os.system("mkdir -p %s " % (save_path))
    feature_save_path = os.path.join(args.save_path, args.task, 'feature')
    os.system("mkdir -p %s " % (feature_save_path))
    label_save_path = os.path.join(args.save_path, args.task, 'label')
    os.system("mkdir -p %s " % (label_save_path))

    for name in name_list:
        out_feature_list = []
        for feature_name in read_feature_list:
            name = os.path.basename(name)
            feature = np.load(os.path.join(args.data_path, feature_name, name))
            if feature_name == 'IR_drop_features_decompressed/power_t':
                for i in range(20):
                    slice = feature[i,:,:]
                    out_feature_list.append(std(resize_cv2(slice)))
            else:
                feature = std(resize_cv2(feature.squeeze()))
                if feature_name == 'routability_features_decompressed/cell_density':
                    macro_region = np.load(
                        os.path.join(
                            args.data_path,
                            args.macro_region_feature,
                            name
                        )
                    )
                    macro_region = resize_mask_cv2(macro_region.squeeze())
                    feature = build_layout_feature(feature, macro_region)
                out_feature_list.append(feature)

        save_npy(out_feature_list, feature_save_path, name)

        out_label_list = []
        for label_name in read_label_list:
            name = os.path.basename(name)
            label = np.load(os.path.join(args.data_path, label_name, name))
            label = np.squeeze(label)
            label = np.clip(label, 1e-6, 50)
            label = (np.log10(resize_cv2(label)) +6) / (np.log10(50)+6)
            out_label_list.append(label)

        save_npy(out_label_list, label_save_path, name)

def parse_args():
    description = "you should add those parameter"
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("--task", default=None, type=str,
                        help='select from IR_drop, IR_Drop_m1_m8, IR_Drop_m1_m6, '
                             'IR_Drop_m1_tm2, IR_Drop_m6_tm2 and M1_M8')
    parser.add_argument("--data_path", default='./data', type=str,
                        help='path to the decompressed dataset')
    parser.add_argument("--save_path", default='./data', type=str,
                        help='path to save training set')
    parser.add_argument("--macro_region_feature",
                        default='routability_features_decompressed/macro_region',
                        type=str,
                        help='macro_region folder used to build layout feature')

    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()
    if args.task == 'IR_drop':
        feature_list = ['m1_features_decompressed/M1_followpin',
        'IR_drop_features_decompressed/power_i', 'IR_drop_features_decompressed/power_s', 'IR_drop_features_decompressed/power_sca', 'IR_drop_features_decompressed/power_all','IR_drop_features_decompressed/power_t']
        label_list = ['IR_drop_features_decompressed/IR_drop']
    elif args.task == 'IR_Drop_m1_m8':
        feature_list = [
            'm1_features_decompressed/M1_followpin',
            'm8_features_decompressed/M8_stripe_m1mask',
            'IR_drop_features_decompressed/power_i',
            'IR_drop_features_decompressed/power_s',
            'IR_drop_features_decompressed/power_sca',
            'IR_drop_features_decompressed/power_all',
            'IR_drop_features_decompressed/power_t',
        ]
        label_list = ['IR_drop_features_decompressed/IR_drop']
    elif args.task == 'IR_Drop_m1_m6':
        feature_list = [
            'm1_features_decompressed/M1_followpin',
            'm6_features_decompressed/M6_stripe_m1mask',
            'IR_drop_features_decompressed/power_i',
            'IR_drop_features_decompressed/power_s',
            'IR_drop_features_decompressed/power_sca',
            'IR_drop_features_decompressed/power_all',
            'IR_drop_features_decompressed/power_t',
        ]
        label_list = ['IR_drop_features_decompressed/IR_drop']
    elif args.task == 'IR_Drop_m1_tm2':
        feature_list = [
            'm1_features_decompressed/M1_followpin',
            'tm2_features_decompressed/TM2_stripe_m1mask',
            'IR_drop_features_decompressed/power_i',
            'IR_drop_features_decompressed/power_s',
            'IR_drop_features_decompressed/power_sca',
            'IR_drop_features_decompressed/power_all',
            'IR_drop_features_decompressed/power_t',
        ]
        label_list = ['IR_drop_features_decompressed/IR_drop']
    elif args.task == 'IR_Drop_m6_tm2':
        feature_list = [
            'm6_features_decompressed/M6_stripe_m1mask',
            'tm2_features_decompressed/TM2_stripe_m1mask',
            'IR_drop_features_decompressed/power_i',
            'IR_drop_features_decompressed/power_s',
            'IR_drop_features_decompressed/power_sca',
            'IR_drop_features_decompressed/power_all',
            'IR_drop_features_decompressed/power_t',
        ]
        label_list = ['IR_drop_features_decompressed/IR_drop']
    elif args.task == 'M1_M8':
        feature_list = [
            'm1_features_decompressed/M1_followpin',
            'm8_features_decompressed/M8_stripe',
        ]
        label_list = ['IR_drop_features_decompressed/IR_drop']
    else:
        raise ValueError(
            'Please specify --task from IR_drop, IR_Drop_m1_m8, IR_Drop_m1_m6, '
            'IR_Drop_m1_tm2, IR_Drop_m6_tm2 and M1_M8')

    name_list = get_sub_path(os.path.join(args.data_path, label_list[0]))
    name_list = sorted(name_list)
    print('processing %s files' % len(name_list))
    save_path = os.path.join(args.save_path, args.task)

    nlist = divide_list(name_list, 1000 )
    process = []
    for list in nlist:
        p = Process(target=pack_data, args=(args, list, feature_list, label_list, save_path))
        process.append(p)
    for p in process:
        p.start()
    for p in process:
        p.join()
