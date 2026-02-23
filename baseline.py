import pandas as pd
import numpy as np
import pickle
import torch
import tqdm
from torch.utils.data import Dataset,DataLoader
import torch.nn.functional as F
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Read the CSV file into a DataFrame
df = pd.read_csv('dataset.csv')
note_frame_rate = (44100, 1024)
beat_frame_rate = (22050, 441)
# Optionally, print the first few rows to verify
def interpolate_and_merge(beat:np.ndarray, note:np.ndarray):
    beat_tensor = torch.from_numpy(beat).float()
    if beat_tensor.dim() == 2:
        beat_tensor = beat_tensor.unsqueeze(0)
    tqdm.tqdm.write(f"[Beat This] Loaded shape: {beat_tensor.shape}")
    note_tensor = torch.from_numpy(note).float()
    if note_tensor.dim() == 2:
        note_tensor = note_tensor.unsqueeze(0)
    tqdm.tqdm.write(f"[CECTC]     Loaded shape: {note_tensor.shape}")
    note_tensor_permuted = note_tensor.permute(0, 2, 1)
    target_length = (beat_tensor.shape[2] * beat_frame_rate[1] * note_frame_rate[0]) / (beat_frame_rate[0] * note_frame_rate[1])
    target_length = int(round(target_length))
    beat_tensor_aligned = F.interpolate(
        beat_tensor, 
        size=(int(target_length),), 
        mode='linear', 
        align_corners=False
    )
    tqdm.tqdm.write(f"[Beat This] Aligned shape: {beat_tensor_aligned.shape} (Time axis aligned to {target_length})")
    
    if beat_tensor_aligned.shape[2] != note_tensor_permuted.shape[2]:
        diff = note_tensor_permuted.shape[2] - beat_tensor_aligned.shape[2]
        if diff > 0:
            beat_tensor_aligned = F.pad(beat_tensor_aligned, (0, diff))
        else:
            beat_tensor_aligned = beat_tensor_aligned[:, :, :note_tensor_permuted.shape[2]]

    fused_tensor = torch.cat([beat_tensor_aligned, note_tensor_permuted], dim=1)
    fused_tensor_permuted = fused_tensor.permute(0, 2, 1)
    return fused_tensor_permuted
epoch = 200
learning_rate = 1e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]).to(device))

def main():
    error_list = []
    input_datas = []
    output_datas = []
    avg_loss = 0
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
        input_data = interpolate_and_merge(beat, posteriorgram)
        input_data = torch.squeeze(input_data, dim=0)
        tqdm.tqdm.write(f"[CAT input] shape: {input_data.shape}")
        
        # Reshape: reorder from [beat, downbeat, on_prob, silence_prob, blank, note 36~83]
        # to [on_prob, silence_prob, beat, downbeat, note 36~83]
        # Original order: indices 0=beat, 1=downbeat, 2=on_prob, 3=silence_prob, 4=blank, 5:=notes
        # New order: on_prob, silence_prob, beat, downbeat, notes (without blank)
        
        reordered = torch.cat([
            input_data[:, 2:3],      # on_prob
            input_data[:, 3:4],      # silence_prob
            input_data[:, 0:1],      # beat
            input_data[:, 1:2],      # downbeat
            input_data[:, 5:]        # notes 36~83 (skip blank at index 4)
        ], dim=1)
        result = torch.from_numpy(result).float()
        loss = criterion(reordered.to(device), result.to(device))
        avg_loss += loss.item()
    avg_loss /= df.shape[0]
    
    print("result:")
    print(f"AVG Loss: {avg_loss}")
if __name__ == "__main__":
    main()