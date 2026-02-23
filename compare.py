import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import mir_eval
import pandas as pd
import tqdm
from beat_this.model.postprocessor import Postprocessor
from sklearn.model_selection import train_test_split
import pickle
import matplotlib.pyplot as plt

# Configuration for frame rates
note_frame_rate = (44100, 1024)
beat_frame_rate = (22050, 441)
postprocessor = Postprocessor(type="minimal")
def process_audio(audio_name, verbose=False, beat_this_threshold=0.07, model_threshold=0.07):
    # Define file paths
    path1 = f"beat_prob/{audio_name}.npy"
    path2 = f"result/output_{audio_name}.pt"
    path3 = f"expect_prob_table/{audio_name}.npy"

    # Check if all required files exist
    files_to_check = [path1, path2, path3]
    all_exist = True
    
    for f in files_to_check:
        if not os.path.exists(f):
            print(f"Skipping: File {f} does not exist.")
            all_exist = False
            break 

    if all_exist:
        if verbose:
            print(f"Processing {audio_name}...")
        
        try:
            # Load files
            beat_prob = np.load(path1)
            output = torch.load(path2)
            expect_prob = np.load(path3)
            if verbose:
                print(f"Successfully loaded all files for {audio_name}.")
            
            # Convert to tensors and ensure 3D (Batch, Channel, Time)
            beat_tensor = torch.from_numpy(beat_prob).float()
            if beat_tensor.dim() == 2:
                beat_tensor = beat_tensor.unsqueeze(0)
                
            expect_prob_tensor = torch.from_numpy(expect_prob).float()
            if expect_prob_tensor.dim() == 2:
                expect_prob_tensor = expect_prob_tensor.unsqueeze(0)
            
            # Permute expect_prob to align dimensions
            expect_prob_tensor_permuted = expect_prob_tensor.permute(0, 2, 1)
            
            # Calculate target length based on frame rate ratios
            target_length = (beat_tensor.shape[2] * beat_frame_rate[1] * note_frame_rate[0]) / (beat_frame_rate[0] * note_frame_rate[1])
            target_length = int(round(target_length))
            
            # Resample beat_tensor to align with note frame rate
            beat_tensor_aligned = F.interpolate(
                beat_tensor, 
                size=(int(target_length),), 
                mode='linear', 
                align_corners=False
            )
            
            # Align length with expect_prob_tensor_permuted
            target_time_steps = expect_prob_tensor_permuted.shape[2]
            diff = target_time_steps - beat_tensor_aligned.shape[2]
            
            if diff > 0:
                # Pad if shorter
                beat_tensor_aligned = F.pad(beat_tensor_aligned, (0, diff))
            else:
                # Crop if longer
                beat_tensor_aligned = beat_tensor_aligned[:, :, :target_time_steps]
            
            # Extract beat and downbeat
            # beat_tensor_aligned shape: (1, 2, time)
            # Squeeze batch dimension to get (2, time)
            squeezed_beats = beat_tensor_aligned.squeeze(dim=0)
            
            beat = squeezed_beats[0]      # First channel: beat
            downbeat = squeezed_beats[1]  # Second channel: downbeat
            beat_this_beat, beat_this_downbeat  = postprocessor(beat, downbeat)
            
            output_permute = output.permute(0, 2, 1)
            squeezed_result = output_permute.squeeze(dim=0)
            result_beat = squeezed_result[2]      # First channel: beat
            result_downbeat = squeezed_result[3]  # Second channel: downbeat
            model_beat, model_downbeat  = postprocessor(result_beat, result_downbeat)
            
            squeezed_expect = expect_prob_tensor_permuted.squeeze(dim=0)
            expect_beat = squeezed_expect[2]      # First channel: beat
            expect_downbeat = squeezed_expect[3]  # Second channel: downbeat
            answer_beat, answer_downbeat  = postprocessor(expect_beat, expect_downbeat)
            
            # print(f"beat this:\n{beat_this_beat}")
            # print(f"model:\n{model_beat}")
            # print(f"expected:\n{answer_beat}")
            beat_this_f_measure = mir_eval.beat.f_measure(answer_beat, beat_this_beat, f_measure_threshold=beat_this_threshold)
            model_f_measure = mir_eval.beat.f_measure(answer_beat, model_beat, f_measure_threshold=model_threshold)
            if verbose:
                print(f"beat this f_measure:{beat_this_f_measure}")
                print(f"model f_measure:{model_f_measure}")
            return beat_this_f_measure, model_f_measure

        except Exception as e:
            print(f"An error occurred while processing: {e}")

if __name__ == "__main__":
    
    # Run main process
    df = pd.read_csv('dataset.csv')
    error_list = []
    input_datas = []
    output_datas = []
    for i, row in tqdm.tqdm(df.iterrows(), total=df.shape[0], desc="loading dataset"):
        tqdm.tqdm.write(row['audio_name'])
        try:
            beat = np.load(row['beat_path'])
        except Exception as e:
            tqdm.tqdm.write(f"[ERROR] beat file {row['beat_path']} is not exist")
            error_list.append(row['audio_name'])
            continue
        try:
            with open(row['posteriorgram_path'], 'rb') as f:
                posteriorgram = pickle.load(f)
        except Exception as e:
            tqdm.tqdm.write(f"[ERROR] posteriorgram file {row['posteriorgram_path']} is not exist")
            error_list.append(row['audio_name'])
            continue
        try:
            result = np.load(row['result_path'])
        except Exception as e:
            tqdm.tqdm.write(f"[ERROR] expect answer file {row['result_path']} is not exist")
            error_list.append(row['audio_name'])
            continue
        
        
        # beat
        posteriorgram = np.array([x[-1] for x in posteriorgram[row['audio_name']]])
        
        input_datas.append(row['audio_name'])
        output_datas.append(result)
    print(f"the file have error: {error_list}")
    print(f"{len(error_list)}")
    X_train, X_temp, y_train, y_temp = train_test_split(input_datas, output_datas, test_size=0.25, random_state=42)
    X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    avg_model_scores = []
    avg_beat_this_scores = []
    threshold_values = []
    for threshold in range(1, 1002, 10):
        beat_this = 0
        model = 0
        
        for test in X_test:
            # print(test)
            b, m = process_audio(test, verbose=False, beat_this_threshold=threshold/10.0, model_threshold=threshold/10.0)
            beat_this += b
            model += m
        model /= len(X_test)
        beat_this /= len(X_test)
        threshold_values.append(threshold/10.0)
        avg_beat_this_scores.append(model)
        avg_model_scores.append(beat_this)
        print(f"[{threshold}]avg beat this f_measure: {beat_this}")
        print(f"[{threshold}]avg model f_measure: {model}")
    plt.figure(figsize=(10, 6))
    
    # Plot both lines
    plt.plot(threshold_values, avg_beat_this_scores, label='Beat This', color='blue', linewidth=2)
    plt.plot(threshold_values, avg_model_scores, label='Model', color='red', linewidth=2)
    
    # Add labels and title
    plt.xlabel('Threshold')
    plt.ylabel('Average F-measure')
    plt.title('Comparison of Beat This vs Model Performance')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save or show the plot
    plt.savefig('performance_comparison.png')
    print("Plot saved as performance_comparison.png")