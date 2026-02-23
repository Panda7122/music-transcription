from pathlib import Path
import pandas
import os
import numpy as np
import tqdm
import pickle
import matplotlib
import matplotlib.pyplot as plt
import tqdm
folder_path = Path("./preprocess_data")
result = []
pitchname = {
    "A":9,
    "Bb":10,
    "B":11,
    "C":0,
    "C#":1,
    "D":2,
    "Eb":3,
    "E":4,
    "F":5,
    "F#":6,
    "G":7,
    "G#":8
}
def tick2frame(tick, beat, n_frames):
    lo, hi = 0, len(beat)
    while lo < hi:
        mid = (lo + hi) // 2
        if beat[mid]['tick'] < tick:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(beat) and beat[lo]['tick'] == tick:
        prev_beat = next_beat = beat[lo]
    else:
        next_beat = beat[lo] if lo < len(beat) else beat[-1]
        prev_beat = beat[lo-1] if lo > 0 else beat[0]
    prev_tick = prev_beat['tick']
    next_tick = next_beat['tick']
    prev_frame = prev_beat['frame']
    next_frame = next_beat['frame']
    if next_tick != prev_tick:
        frame = prev_frame + (tick - prev_tick) * (next_frame - prev_frame) / (next_tick - prev_tick)
    else:
        frame = prev_frame
    frame_idx = int(round(frame))
    frame_idx = max(0, min(n_frames - 1, frame_idx))
    return frame_idx
spf = 1024/44100
# spf = 441/22050

# 1024/44100 = sec per frame
# spf * TQPN * beatPerBar
octave = lambda x: 12 * (int(x) + 1)
metadata = pandas.read_csv("./meta.csv")
def lower_bound(target_tick, seq):
    lo, hi = 0, len(seq)
    while lo < hi:
        mid = (lo + hi) // 2
        if seq[mid]['tick'] < target_tick:
            lo = mid + 1
        else:
            hi = mid
    return seq[lo]['frame'] if lo < len(seq) else seq[-1]['frame']
if folder_path.exists():
    # .iterdir() iterates over the directory
    # .is_file() checks if the entry is a file (not a folder)
    files = [f.name for f in folder_path.iterdir() if f.is_file()]
    for f in tqdm.tqdm(files):
        tqdm.tqdm.write(f"{f}")
        note = []
        df = pandas.read_csv(f"./preprocess_data/{f}")
        filename = os.path.splitext(f)[0]
        tpqn = int(metadata.loc[metadata['audio_id'] == filename, 'TPQN'].values[0])
        notes = []
        maxtick=0
        for index, row in df.iterrows():
            pitch = row['pitch(qpr)']
            onset = row['onset(qpr)']
            offset = row['offset(qpr)']
            maxtick = max(maxtick, offset)
            notes.append({
                "onset": onset,
                "offset": offset,
                "pitch": min(83, max(36, pitchname[pitch[:-1]]+octave(pitch[-1])-12))
            })
        meterInfo = []
        bpmInfo = []
        with open(f"JBM/qpr_vocal/{filename}_qpr.txt", 'r') as f:
            lines = [line for line in f.read().split('\n') if line.strip()]
            for line in lines:
                if line[:2] == '# ':
                    if line[2:].startswith("Meter"):
                        meterInfo.append({
                            "tick": int(line.split('\t')[1]),
                            "beat_per_bar": int(line.split('\t')[2]),
                            "note_per_beat": int(line.split('\t')[3]),
                            "downbeat_rate": int(line.split('\t')[4]),
                        })
                    elif line[2:].startswith("SPQN"):
                        bpmInfo.append({
                            "tick": int(line.split('\t')[1]),
                            "BPM": float(line.split('\t')[3])
                        })
        beat = [{
        'frame':0,
        'tick': 0
        }]
        downbeat = [{
        'frame':0,
        'tick': 0
        }]
        nowMeter = 0
        nowBpm = 0
        counter = 1
        while beat[-1]['tick'] <= maxtick:
            if meterInfo[nowMeter]['note_per_beat'] == 0:
                now_tick = beat[-1]['tick']+tpqn
            else:
                now_tick = beat[-1]['tick']+tpqn*4/meterInfo[nowMeter]['note_per_beat']
            now_frame = beat[-1]['frame'] + 60/(bpmInfo[nowBpm]['BPM']*spf)
            beat.append({
                'frame':now_frame,
                'tick': now_tick
            })
            if len(meterInfo) > nowMeter+1 and meterInfo[nowMeter+1]['tick'] <= now_tick:
                nowMeter += 1
                counter = 0
            if len(bpmInfo) > nowBpm+1 and bpmInfo[nowBpm+1]['tick'] <= now_tick:
                nowBpm += 1
            if counter == 0:
                downbeat.append({
                    'frame':now_frame,
                    'tick': now_tick
                })
            counter += 1
            # print(meterInfo[nowMeter])
            if meterInfo[nowMeter]['beat_per_bar'] == 0:
                counter = 0
            else:
                counter %= meterInfo[nowMeter]['beat_per_bar']
        
        #on_prob,  silence_prob, beat, downbeat, note 36~83
        
        with open(f"./raw_logits/{filename}.pkl", "rb") as pf:
            raw_logits = pickle.load(pf)
        n_frames = len(raw_logits[f'{filename}'])
        resultTable = np.zeros((n_frames, 52), dtype=float)
        resultTable[:, 1] = 1.0
        for note in notes:
            onset_tick = note['onset']
            onset_frame_idx = tick2frame(onset_tick, beat, n_frames)
            offset_tick = note['offset']
            offset_frame_idx = tick2frame(offset_tick, beat, n_frames)
            # print(note['pitch'])
            if 36 <= note['pitch'] <= 83:            
                resultTable[onset_frame_idx:offset_frame_idx+1, 4 + note['pitch'] - 36] = 1
            resultTable[onset_frame_idx:offset_frame_idx+1, 1] = 0 # silence
            resultTable[onset_frame_idx, 0] = 1 # onset
        for b in beat:
            # print(b)
            if int(round(b['frame'])) < n_frames:
                resultTable[int(round(b['frame'])), 2] = 1 # beat
        for b in downbeat:
            if int(round(b['frame'])) < n_frames:
                resultTable[int(round(b['frame'])), 3] = 1 # downbeat
        # matplotlib.use('Agg')
        os.makedirs("verify", exist_ok=True)
        os.makedirs(f"verify/{filename}", exist_ok=True)
        plt.figure(figsize=(12, 4))
        x = np.arange(resultTable.shape[0]) * spf
        plt.plot(x, resultTable[:, 0], linewidth=1)
        plt.title(f"{filename} onset")
        plt.xlabel("time (second)")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(f"./verify/{filename}/onset.png")
        plt.close()
        
        plt.figure(figsize=(12, 4))
        x = np.arange(resultTable.shape[0]) * spf
        plt.plot(x, resultTable[:, 1], linewidth=1)
        plt.title(f"{filename} silence")
        plt.xlabel("time (second)")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(f"./verify/{filename}/silence.png")
        plt.close()
        
        plt.figure(figsize=(12, 4))
        x = np.arange(resultTable.shape[0]) * spf
        plt.plot(x, resultTable[:, 2], linewidth=1)
        plt.title(f"{filename} beat")
        plt.xlabel("time (second)")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(f"./verify/{filename}/beat.png")
        plt.close()
        
        plt.figure(figsize=(12, 4))
        x = np.arange(resultTable.shape[0]) * spf
        plt.plot(x, resultTable[:, 3], linewidth=1)
        plt.title(f"{filename} downbeat")
        plt.xlabel("time (second)")
        plt.ylabel("probability")
        plt.tight_layout()
        plt.savefig(f"./verify/{filename}/downbeat.png")
        plt.close()
        
        for i in range(36, 84):
            plt.figure(figsize=(12, 4))
            x = np.arange(resultTable.shape[0]) * spf
            plt.plot(x, resultTable[:, i-36+4], linewidth=1)
            plt.title(f"{filename} pitch {i}")
            plt.xlabel("time (second)")
            plt.ylabel("probability")
            plt.tight_layout()
            plt.savefig(f"./verify/{filename}/pitch_{i}.png")
            plt.close()
        # save resultTable
        os.makedirs("expect_prob_table", exist_ok=True)
        np.save(f"expect_prob_table/{filename}.npy", resultTable)
        # print(resultTable)
        tqdm.tqdm.write(f"{resultTable}")
        tqdm.tqdm.write(f"{resultTable.shape}")
        
        
        
            
else:
    print("Directory not found.")
    
    