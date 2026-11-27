"""Paper-protocol preprocessing, adapted from the original MIT-licensed workflow.

See NOTICE for attribution. Raw scientific transformations retain their
original implementation; output paths and CLI options are made portable.
"""

import argparse
import os
import random

import mne
import numpy as np
from sklearn.utils import shuffle

import json

def mvnn(epoched_train, epoched_test):
    """Estimate session whitening on training data and apply it to both splits."""
    from scipy.linalg import fractional_matrix_power
    from sklearn.discriminant_analysis import _cov
    from tqdm import tqdm

    channels = epoched_train.shape[2]
    covariance_by_condition = np.empty((len(epoched_train), channels, channels))
    for index in tqdm(range(len(epoched_train)), desc="Training covariance"):
        covariance_by_condition[index] = np.mean(
            [_cov(repetition.T, shrinkage="auto") for repetition in epoched_train[index]], axis=0
        )
    whitening = fractional_matrix_power(covariance_by_condition.mean(axis=0), -0.5)

    def whiten(data):
        epochs = data.reshape(-1, data.shape[2], data.shape[3])
        return (epochs.swapaxes(1, 2) @ whitening).swapaxes(1, 2).reshape(data.shape)

    return whiten(epoched_train), whiten(epoched_test)


# Preprocess EEG Data
def preprocess(data_path:str, data_part:str, channels_order, args, seed:int):
    eeg_data = np.load(data_path, allow_pickle=True).item()
    ch_names = eeg_data['ch_names']
    sfreq = eeg_data['sfreq']
    ch_types = eeg_data['ch_types']
    eeg_data = eeg_data['raw_eeg_data']
    
    # Convert to MNE raw format
    print("Convert to MNE raw format:")
    info = mne.create_info(ch_names, sfreq, ch_types)
    raw = mne.io.RawArray(eeg_data, info)
    del eeg_data
    
    # Get events and drop stimulation channel
    events = mne.find_events(raw, stim_channel='stim')
    channels = [ch for ch in raw.info['ch_names'] if ch != 'stim']
    print("\nAll channels:", channels)
    raw.pick(channels)
    raw.reorder_channels(channels_order)
    
    # Reject the target trials (event 99999)
    idx_target = np.where(events[:,2] == 99999)[0]
    events = np.delete(events, idx_target, 0)
    
    # Epoching and baseline correction
    print("\nEpoching and baseline correction:")
    epochs = mne.Epochs(raw, events, tmin=-args.baseline_duration, tmax=args.after_duration, baseline=(None,0), preload=True) # -.1 to 0 just for baseline correction
    del raw
    
    # Resampling
    if args.rfreq > sfreq or args.rfreq < 0:
        print("Invalid resampling frequence")
    elif args.rfreq == sfreq or args.rfreq == 0:
        print("No resampling")
    else:
        epochs.resample(args.rfreq)
            
    # Get channels and times relevant to sample points
    ch_names = epochs.info['ch_names'] # Same as channels
    times = epochs.times
    freq = epochs.info['sfreq']
    
    print("Ordered channels:", ch_names)

    # Get data, events and image condition
    data = epochs.get_data()
    events = epochs.events[:,2]
    # For training data, each 10 conditions represent an object
    img_conditions = np.unique(events) # Ordered from smallest to largest
    del epochs
    
    # Select only a maximum number of EEG repetitions
    if data_part == "test":
        max_rep = 20
    elif data_part == "train":
        max_rep = 2 # Each session only uses half of the training image

    # Sorted data matrix of shape:
    # Image conditions × EEG repetitions × EEG channels × EEG time points
    start = int(np.argmin(np.abs(times)))
    stop = start + int(round(args.after_duration * freq))
    if stop > data.shape[-1]:
        raise ValueError("Epochs do not cover the complete post-stimulus window")
    sorted_data = np.zeros((len(img_conditions), max_rep, data.shape[1], stop - start))
    for i in range(len(img_conditions)):
        idx = np.where(events == img_conditions[i])[0] # Find the indices of the selected image condition
        idx = shuffle(idx, random_state=seed, n_samples=max_rep) # Randomly select only the max number of EEG repetitions
        sorted_data[i] = data[idx, :, start:stop]
    del data
    
    return sorted_data, img_conditions, ch_names, times[start:stop], freq


# Save EEG data in npy file, all data for a subject were saved into one file.
def save_eeg_subject(epoched_data, precision, output_dir):
    ### Merge and save the test data ###
    for s in range(len(epoched_data["test"])):
        if s == 0:
            merged_test = epoched_data["test"][0]["data"]
        else:
            merged_test = np.append(merged_test, epoched_data["test"][s]["data"], 1)
    if precision == "fp16":
        merged_test = merged_test.astype(np.float16)
    elif precision == "fp32":
        merged_test = merged_test.astype(np.float32)
    elif precision == "fp64":
        merged_test = merged_test.astype(np.float64)
    # 200 * 80 * 63 * 250
    # reshape
    merged_test = merged_test.reshape(200, 1, 80, 63, 250)
    print("test data shape:", merged_test.shape)

    np.save(os.path.join(output_dir, "test.npy"), merged_test)

    ### Merge and save the training data ###
    for s in range(len(epoched_data["train"])):
        if s == 0:
            white_data = epoched_data["train"][0]["data"]
            img_cond = epoched_data["train"][0]["img_conditions"]
        else:
            white_data = np.append(white_data, epoched_data["train"][s]["data"], 0)
            img_cond = np.append(img_cond, epoched_data["train"][s]["img_conditions"], 0)
    # Data matrix of shape:
    # Image conditions × EGG repetitions × EEG channels × EEG time points
    merged_train = np.zeros((len(np.unique(img_cond)), white_data.shape[1]*2,
        white_data.shape[2],white_data.shape[3]))
    for i in range(len(np.unique(img_cond))):
        # Find the indices of the selected category
        idx = np.where(img_cond == i+1)[0]
        for r in range(len(idx)):
            if r == 0:
                ordered_data = white_data[idx[r]]
            else:
                ordered_data = np.append(ordered_data, white_data[idx[r]], 0)
        merged_train[i] = ordered_data
    
    if precision == "fp16":
        merged_train = merged_train.astype(np.float16)
    elif precision == "fp32":
        merged_train = merged_train.astype(np.float32)
    elif precision == "fp64":
        merged_train = merged_train.astype(np.float64)
    # 16540 * 4 * 63 * 250
    # reshape
    merged_train = merged_train.reshape(1654, 10, 4, 63, 250)
    print("train data shape:", merged_train.shape)
    
    np.save(os.path.join(output_dir, "train.npy"), merged_train)
    return merged_train.shape, merged_test.shape

if __name__ == "__main__":
    # Get input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', type=int, default=list(range(1, 11)))
    parser.add_argument('--overwrite', action='store_true', help='Replace existing participant arrays explicitly')
    parser.add_argument('--raw-data-dir', default='./data/things_eeg/raw_eeg', type=str, help="raw data directory")
    parser.add_argument('--output-dir', default='./data/things_eeg/neural', type=str, help="output directory")
    parser.add_argument("--precision", default="fp32", type=str, choices=["fp64", "fp32", "fp16"], help="precision: float32 or float16")
    parser.add_argument("--seed", type=int, default=20200220, help="random seed for reproducible results")
    args = parser.parse_args()
    if not args.subjects or len(set(args.subjects)) != len(args.subjects) or any(s < 1 or s > 10 for s in args.subjects):
        parser.error('Choose distinct participant IDs from 1 to 10')
    args.rfreq, args.baseline_duration, args.after_duration = 250, .2, 1.0
    for subject in args.subjects:
        folder = os.path.join(args.output_dir, f'sub-{subject:02d}')
        if os.path.exists(folder) and not args.overwrite:
            raise FileExistsError(f'{folder} already exists; choose a new output or use --overwrite')

    # Print input arguments
    print('\nInput arguments:')
    for key, val in vars(args).items():
        print('{:20} {}'.format(key, val))

    # Set random seed for reproducible results
    seed = args.seed
    random.seed(seed)
    
    channels_order = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3',
                    'F1', 'F2', 'F4', 'F6', 'F8', 'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 
                    'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1',
                    'Cz', 'C2', 'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 
                    'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7', 'P5', 'P3', 'P1',
                    'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8',
                    'O1', 'Oz', 'O2']
    
    sub_range = args.subjects
    ses_range = range(1, 5)

    # Preprocess data of each subjects seperately
    for sub_id in sub_range:
        # Check if the subject has been processed
        print(f"\nProcessing Subject {sub_id}...")

        epoched_data = {"train": [], "test": []}
        for ses in ses_range:
            # Load EEG data from file
            print(f"\nSubject {sub_id}, Session {ses}\n")
            
            eeg_dir = os.path.join(args.raw_data_dir, 'sub-' + format(sub_id,'02'), 'ses-' + format(ses,'02'))
            print("---Processing Data---")
            train_eeg_path = os.path.join(eeg_dir, 'raw_eeg_training.npy')
            train_data, train_img_conditions, train_ch_names, train_times, train_freq = preprocess(train_eeg_path, "train", channels_order, args, seed)
            
            test_eeg_path = os.path.join(eeg_dir, 'raw_eeg_test.npy')
            test_data, test_img_conditions, test_ch_names, test_times, test_freq = preprocess(test_eeg_path, "test", channels_order, args, seed)
            
            ch_names = train_ch_names
            times = train_times
            print("---Training-only MVNN---")
            train_data, test_data = mvnn(train_data, test_data)
            epoched_data['train'].append({"data": train_data, "img_conditions": train_img_conditions, "sub_id": sub_id})
            epoched_data['test'].append({"data": test_data, "img_conditions": test_img_conditions, "sub_id": sub_id})
        print("Saving...")
        save_dir = os.path.join(args.output_dir, 'sub-'+format(sub_id,'02'))
        os.makedirs(save_dir, exist_ok=True)
        merged_train_shape, merged_test_shape = save_eeg_subject(epoched_data, args.precision, save_dir)

    times = np.round(times, 3)
    # save ch_names and times as json
    info_dict = {
        "ch_names": ch_names,
        "times": times.tolist(),
        "baseline_duration": args.baseline_duration,
        "after_duration": args.after_duration,
        "normalization": "mvnn",
        "sfreq": train_freq,
        "precision": args.precision,
        "seed": args.seed,
        "train_data_shape": merged_train_shape,
        "test_data_shape": merged_test_shape
    }
    with open(os.path.join(args.output_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info_dict, f, indent=4, ensure_ascii=False)
