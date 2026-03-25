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
import argparse
import os
from datetime import datetime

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

def calculate_loss(output, label, onset_criterion,silence_criterion,beat_criterion,downbeat_criterion):
    output_permute = output.permute(0, 2, 1)
    label_permute = label.permute(0, 2, 1)
    onset_loss = onset_criterion(output_permute[:,0:1,:], label_permute[:,0:1,:])
    silence_loss = silence_criterion(output_permute[:,1:2,:], label_permute[:,1:2,:])
    beat_loss = beat_criterion(output_permute[:,2:3,:], label_permute[:,2:3,:])
    downbeat_loss = downbeat_criterion(output_permute[:,3:4,:], label_permute[:,3:4,:])
    return onset_loss, silence_loss, beat_loss, downbeat_loss

class LSTMModel(torch.nn.Module):
    def __init__(self, input_dim=86, hidden_dim=128, output_dim=4, num_layers=2, kernal_size=31):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.input_projection = torch.nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.lstm_input_projection = torch.nn.Conv1d(hidden_dim, hidden_dim*2, kernel_size=1)
        self.input_projection2 = torch.nn.Conv1d(hidden_dim*2, hidden_dim, kernel_size=1)
        
        self.conv1 = torch.nn.Conv1d(input_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        self.conv2 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        self.conv3 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        self.conv4 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        
        self.conv5 = torch.nn.Conv1d(hidden_dim*2, hidden_dim, kernel_size=kernal_size,padding='same')
        self.conv6 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        self.conv7 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        self.conv8 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernal_size,padding='same')
        self.lstm = torch.nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if num_layers > 1 else 0
        )
        
        self.fc = torch.nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        input_onset = x[:,:,2:3]
        input_silence = x[:,:,4:5]
        input_beat = x[:,:,0:1]
        input_downbeat = x[:,:,1:2]
        input_data = torch.cat((input_onset, input_silence, input_beat, input_downbeat), dim=2)
        x = x.permute(0, 2, 1)
        # x shape: (batch, time, 53)
        residual1 = self.input_projection(x)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x + residual1
        
        residual2 = x
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = x + residual2
        
        residual_lstm = self.lstm_input_projection(x).permute(0, 2, 1)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)  # lstm_out shape: (batch, time, hidden_dim*2)
        x = x + residual_lstm
        x = x.permute(0, 2, 1)
        
        residual3 = self.input_projection2(x)
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = x + residual3
        residual4 = x
        x = F.relu(self.conv7(x))
        x = F.relu(self.conv8(x))
        x = x + residual4
        x = x.permute(0, 2, 1)
        x = self.fc(x)  # x shape: (batch, time, 4)
        x  = x + input_data
        return x
class musicDataset(Dataset):
    def __init__(self, input, output):
        self.data = [d['data'] for d in input]
        self.filename = [d['audio_name'] for d in input]
        self.label = output

    def __getitem__(self,index):
        return self.filename[index], self.data[index],self.label[index]

    def __len__(self):
        return len(self.data)
def main(args):
    epoch = args.epoch
    learning_rate = args.learning_rate
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    onset_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(args.onset_positive_weight)]).to(device)).to(device)
    silence_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(args.silence_positive_weight)]).to(device)).to(device)
    beat_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(args.beat_positive_weight)]).to(device)).to(device)
    downbeat_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(args.downbeat_positive_weight)]).to(device)).to(device)
    error_list = []
    input_datas = []
    output_datas = []
    for _, row in tqdm.tqdm(df.iterrows(), total=df.shape[0], desc="loading dataset"):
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
        input_datas.append({
            "audio_name": row['audio_name'],
            "data": input_data})
        output_datas.append(result)
        nonzero = np.count_nonzero(result[:, 0])
        zero = result.shape[0]-nonzero
        tqdm.tqdm.write(f"[CAT output] nonzero: {nonzero} zero: {zero}")
    # compute average non-zero count for column 0 across all examples
    nonzero_counts = [int(np.count_nonzero(y[:, 0])) for y in output_datas]
    zero_counts = [int(y.shape[0]-np.count_nonzero(y[:, 0])) for y in output_datas]
    avg_nonzero = float(sum(nonzero_counts) / len(nonzero_counts)) if nonzero_counts else 0.0
    avg_zero = float(sum(zero_counts) / len(zero_counts)) if zero_counts else 0.0
    avg_ratio = avg_zero / avg_nonzero if avg_nonzero != 0 else None
    tqdm.tqdm.write(f"[Dataset] Samples: {len(output_datas)} | Avg nonzero (count): {avg_nonzero:.2f} | Avg nonzero (ratio): {avg_ratio:.4f}")
    with open(args.train_set_list, 'r') as f:
        train_set_list = [line for line in f.read().splitlines() if line.strip()]
    with open(args.valid_set_list, 'r') as f:
        valid_set_list = [line for line in f.read().splitlines() if line.strip()]
    with open(args.test_set_list, 'r') as f:
        test_set_list = [line for line in f.read().splitlines() if line.strip()]
    X_train = []
    y_train = []
    X_valid = []
    y_valid = []
    X_test = []
    y_test = []
    for input, output in list(zip(input_datas, output_datas)):
        if input['audio_name'] in train_set_list:
            X_train.append(input)
            y_train.append(output)
        elif input['audio_name'] in valid_set_list:
            X_valid.append(input)
            y_valid.append(output)
        elif input['audio_name'] in test_set_list:
            X_test.append(input)
            y_test.append(output)
    os.makedirs(args.save_dir, exist_ok=True)
    tqdm.tqdm.write(f"[Dataset] Train: {len(X_train)} | Valid: {len(X_valid)} | Test: {len(X_test)}")
    # all_dataset = musicDataset(input_data, output_datas)
    train_set = musicDataset(X_train, y_train)
    valid_set = musicDataset(X_valid, y_valid)
    test_set = musicDataset(X_test, y_test)
    training_set_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    validation_set_loader = DataLoader(valid_set, batch_size=1, shuffle=True)
    test_set_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    model = LSTMModel().to(device)
    model.train()
    training_total_loss = []
    training_onset_loss = []
    training_silence_loss = []
    training_beat_loss = []
    training_downbeat_loss = []
    validation_total_loss = []
    validation_onset_loss = []
    validation_silence_loss = []
    validation_beat_loss = []
    validation_downbeat_loss = []
    min_val_loss = float('inf')
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    for e in tqdm.trange(epoch, position=0, desc="epoch", leave=False):
        average_training_total_loss = 0
        average_training_onset_loss = 0
        average_training_silence_loss = 0
        average_training_beat_loss = 0
        average_training_downbeat_loss = 0
        average_validation_total_loss = 0
        average_validation_onset_loss = 0
        average_validation_silence_loss = 0
        average_validation_beat_loss = 0
        average_validation_downbeat_loss = 0
        for name, data, label in tqdm.tqdm(training_set_loader, position=1, desc="training step", leave=False):
            data = data.to(device)
            label = label.to(device).float()
            label = label[:, :, :4]
            output = model(data)
            onset_loss, silence_loss, beat_loss, downbeat_loss = calculate_loss(output, label,onset_criterion,silence_criterion,beat_criterion,downbeat_criterion)
            loss = onset_loss + silence_loss + beat_loss + downbeat_loss
            average_training_total_loss += loss.item()
            average_training_onset_loss += onset_loss.item()
            average_training_silence_loss += silence_loss.item()
            average_training_beat_loss += beat_loss.item()
            average_training_downbeat_loss += downbeat_loss.item()
            # tqdm.tqdm.write(f"[Epoch {e}] Training loss: {loss.item()}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        average_training_total_loss /= len(training_set_loader)
        training_total_loss.append(average_training_total_loss)
        average_training_onset_loss /= len(training_set_loader)
        training_onset_loss.append(average_training_onset_loss)
        average_training_silence_loss /= len(training_set_loader)
        training_silence_loss.append(average_training_silence_loss)
        average_training_beat_loss /= len(training_set_loader)
        training_beat_loss.append(average_training_beat_loss)
        average_training_downbeat_loss /= len(training_set_loader)
        training_downbeat_loss.append(average_training_downbeat_loss)
        tqdm.tqdm.write(f"[Epoch {e}] Avg Training loss: {average_training_total_loss:.6f}; "
                   f"Onset: {average_training_onset_loss:.6f}, Silence: {average_training_silence_loss:.6f}, "
                   f"Beat: {average_training_beat_loss:.6f}, Downbeat: {average_training_downbeat_loss:.6f}")
        with torch.no_grad():
            for name, data, label in tqdm.tqdm(validation_set_loader, position=1, desc="validation step", leave=False):
                data = data.to(device)
                label = label.to(device)
                label = label[:, :, :4]
                output = model(data)
                onset_loss, silence_loss, beat_loss, downbeat_loss = calculate_loss(output, label,onset_criterion,silence_criterion,beat_criterion,downbeat_criterion)
                val_loss = onset_loss + silence_loss + beat_loss + downbeat_loss
                average_validation_total_loss += val_loss.item()
                average_validation_onset_loss += onset_loss.item()
                average_validation_silence_loss += silence_loss.item()
                average_validation_beat_loss += beat_loss.item()
                average_validation_downbeat_loss += downbeat_loss.item()
            average_validation_total_loss /= len(validation_set_loader)
            validation_total_loss.append(average_validation_total_loss)
            average_validation_onset_loss /= len(validation_set_loader)
            validation_onset_loss.append(average_validation_onset_loss)
            average_validation_silence_loss /= len(validation_set_loader)
            validation_silence_loss.append(average_validation_silence_loss)
            average_validation_beat_loss /= len(validation_set_loader)
            validation_beat_loss.append(average_validation_beat_loss)
            average_validation_downbeat_loss /= len(validation_set_loader)
            validation_downbeat_loss.append(average_validation_downbeat_loss)
            tqdm.tqdm.write(f"[Epoch {e}] Avg Validation loss: {average_validation_total_loss:.6f}; "
                   f"Onset: {average_validation_onset_loss:.6f}, Silence: {average_validation_silence_loss:.6f}, "
                   f"Beat: {average_validation_beat_loss:.6f}, Downbeat: {average_validation_downbeat_loss:.6f}")
            
            if average_validation_total_loss < min_val_loss:
                min_val_loss = average_validation_total_loss
                best_model_path = os.path.join(args.save_dir, "best_model.pt")
                torch.save(model.state_dict(), best_model_path)
                tqdm.tqdm.write(f"[Saved] New best model saved to {best_model_path} with loss {min_val_loss:.6f}")
    # Plot total loss
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(training_total_loss) + 1)
    plt.plot(epochs, training_total_loss, label='Train Total')
    plt.plot(epochs, validation_total_loss, label='Val Total')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir,'loss_total.png'))
    plt.close()

    # Plot component losses
    plt.figure(figsize=(12, 8))
    plt.plot(epochs, training_onset_loss, label='Train Onset')
    plt.plot(epochs, validation_onset_loss, label='Val Onset')
    plt.plot(epochs, training_silence_loss, label='Train Silence')
    plt.plot(epochs, validation_silence_loss, label='Val Silence')
    plt.plot(epochs, training_beat_loss, label='Train Beat')
    plt.plot(epochs, validation_beat_loss, label='Val Beat')
    plt.plot(epochs, training_downbeat_loss, label='Train Downbeat')
    plt.plot(epochs, validation_downbeat_loss, label='Val Downbeat')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Component Losses (Onset / Silence / Beat / Downbeat)')
    plt.legend(ncol=2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir,'loss_components.png'))
    plt.close()
    average_test_total_loss = 0
    average_test_onset_loss = 0
    average_test_silence_loss = 0
    average_test_beat_loss = 0
    average_test_downbeat_loss = 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(args.save_dir,f"model_{timestamp}.pt")
    torch.save(model.state_dict(), model_path)
    tqdm.tqdm.write(f"[Saved] Model saved to {model_path}")
    
    os.makedirs(os.path.join(f"{args.save_dir}",f'train'), exist_ok=True)
    os.makedirs(os.path.join(f"{args.save_dir}",f'valid'), exist_ok=True)
    os.makedirs(os.path.join(f"{args.save_dir}",f'test'), exist_ok=True)
    
    with torch.no_grad():
        for name, data, label in tqdm.tqdm(training_set_loader, position=0, desc="generating"):
            data = data.to(device)
            output = model(data)
            name = name[0]
            torch.save(output, os.path.join(f"{args.save_dir}",f'train/{name}.pt') )
        for name, data, label in tqdm.tqdm(validation_set_loader, position=0, desc="generating"):
            data = data.to(device)
            output = model(data)
            name = name[0]
            torch.save(output, os.path.join(f"{args.save_dir}",f'valid/{name}.pt') )
        for name, data, label in tqdm.tqdm(test_set_loader, position=0, desc="evaluating"):
            data = data.to(device)
            label = label.to(device)
            label = label[:, :, :4]
            output = model(data)
            name = name[0]
            torch.save(output, os.path.join(f"{args.save_dir}",f'test/{name}.pt') )
            onset_loss, silence_loss, beat_loss, downbeat_loss = calculate_loss(output, label,onset_criterion,silence_criterion,beat_criterion,downbeat_criterion)
            test_loss = onset_loss + silence_loss + beat_loss + downbeat_loss
            
            average_test_total_loss += test_loss.item()
            average_test_onset_loss += onset_loss.item()
            average_test_silence_loss += silence_loss.item()
            average_test_beat_loss += beat_loss.item()
            average_test_downbeat_loss += downbeat_loss.item()
    average_test_total_loss/=len(test_set_loader)
    average_test_onset_loss/=len(test_set_loader)
    average_test_silence_loss/=len(test_set_loader)
    average_test_beat_loss/=len(test_set_loader)
    average_test_downbeat_loss/=len(test_set_loader)
    print("result:")
    safe_mean = lambda lst: (float(sum(lst) / len(lst)) if len(lst) > 0 else float('nan'))

    print(f"AVG Training Total Loss: {safe_mean(training_total_loss):.6f}")
    print(f"AVG Training Onset Loss: {safe_mean(training_onset_loss):.6f}")
    print(f"AVG Training Silence Loss: {safe_mean(training_silence_loss):.6f}")
    print(f"AVG Training Beat Loss: {safe_mean(training_beat_loss):.6f}")
    print(f"AVG Training Downbeat Loss: {safe_mean(training_downbeat_loss):.6f}")
    print(f"AVG Validation Total Loss: {safe_mean(validation_total_loss):.6f}")
    print(f"AVG Validation Onset Loss: {safe_mean(validation_onset_loss):.6f}")
    print(f"AVG Validation Silence Loss: {safe_mean(validation_silence_loss):.6f}")
    print(f"AVG Validation Beat Loss: {safe_mean(validation_beat_loss):.6f}")
    print(f"AVG Validation Downbeat Loss: {safe_mean(validation_downbeat_loss):.6f}")
    print(f"Testing Total Loss: {average_test_total_loss:.6f}")
    print(f"Testing Onset Loss: {average_test_onset_loss:.6f}")
    print(f"Testing Silence Loss: {average_test_silence_loss:.6f}")
    print(f"Testing Beat Loss: {average_test_beat_loss:.6f}")
    print(f"Testing Downbeat Loss: {average_test_downbeat_loss:.6f}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='training transcription model')
    parser.add_argument('--onset_positive_weight', default=1.0, type=float, help='onset column\'s positive_weight')
    parser.add_argument('--silence_positive_weight', default=1.0, type=float, help='silence column\'s positive_weight')
    parser.add_argument('--beat_positive_weight', default=1.0, type=float, help='beat  column\'s positive_weight')
    parser.add_argument('--downbeat_positive_weight', default=1.0, type=float, help='downbeat column\'s positive_weight')
    parser.add_argument('--epoch', default=100, type=int, help='training epoch')
    parser.add_argument('--learning_rate', default=1e-4, type=float, help='learning rate')
    parser.add_argument('--save_dir', default="./result", help='result save dir')
    parser.add_argument('--train_set_list', default="JBM/list_ID_JBM3000_train.txt", help="file path that how to split train")
    parser.add_argument('--valid_set_list', default="JBM/list_ID_JBM3000_validation.txt", help="file path that how to split valid")
    parser.add_argument('--test_set_list', default="JBM/list_ID_JBM3000_test.txt", help="file path that how to split test")
    

    args = parser.parse_args()
    main(args)
"""
TODO:
save best/last epoch model result
"""
