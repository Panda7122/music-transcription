import os
import torch
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import torch.nn.functional as F
import tqdm
import matplotlib.pyplot as plt
import mir_eval
import math
from scipy import stats
import argparse
# Directory containing .pt files
parser = argparse.ArgumentParser(description='post processing argument')
parser.add_argument('--result_dir', default="./result/", help='result of model')
parser.add_argument('--eval_dir', default="./eval/", help='eval output path')
parser.add_argument('--note_posteriorgram_dir', default="./raw_logits/", help='model input note posteriorgram')
parser.add_argument('--beat_posteriorgram_dir', default="./beat_prob/", help='model input beat posteriorgram')
parser.add_argument('--expect_result_dir', default="./expect_prob_table/", help='expect output dir')
parser.add_argument('--onset_threshold', default=0.5, type=float, help='onset threshold')
parser.add_argument('--silence_threshold', default=0.5, type=float, help='silence threshold')
parser.add_argument('--beat_threshold', default=0.5, type=float, help='beat threshold')
parser.add_argument('--downbeat_threshold', default=0.5, type=float, help='downbeat threshold')
args = parser.parse_args()
result_dir = Path(args.result_dir)
threshold = {
    "onset": 0.5,
    "silence":0.5,
    "beat":0.5,
    "downbeat":0.5,
}
pitch2hz = lambda p: 440.0 * 2 ** ((p - 69) / 12.0)
hz2pitch = lambda hz: 69 + 12 * math.log2(hz / 440.0)
spf = (1024, 44100)
note_frame_rate = (44100, 1024)
beat_frame_rate = (22050, 441)
beat_per_bar = 4
note_per_beat = 4 # assumtion it alway 4/4
pitch2str = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
noteid2str = lambda x: (pitch2str[(x)%12]+str(((x)//12)-1))
def str2noteid(s: str) -> int:
    """
    Convert note string (e.g. "C4", "C#3", "Eb5") back to note id compatible with noteid2str.
    """
    letter = s[0].upper()
    accidental = ''
    rest = s[1:]
    if rest and rest[0] in ('#', 'b', 'B'):
        accidental = '#' if rest[0] == '#' else 'b'
        octave_part = rest[1:]
    else:
        octave_part = rest
    pitch_str = letter + accidental
    octave = int(octave_part)
    index = pitch2str.index(pitch_str)
    note_id = 12 * (octave + 1) + index
    return int(note_id)
error_count = 0
TPQN = 480
def draw_compare(filename:str, filetype:str, expect:np.ndarray, predict:torch.Tensor, inputs:torch.Tensor):
    frames = np.arange(expect.shape[0])
    # predict = torch.sigmoid(predict).cpu().numpy()
    eval_dir = os.path.join(args.eval_dir, filetype)
    file_dir = os.path.join(eval_dir, f"{filename}")
    predict = predict.cpu().numpy()
    inputs = inputs.cpu().numpy()
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(file_dir, exist_ok=True)
    gap = 1000
    for start_idx in range(0, expect.shape[0], gap):
        end_idx = min(start_idx + gap, expect.shape[0])
        curr_frames = frames[start_idx:end_idx]
        curr_expect = expect[start_idx:end_idx]
        curr_predict = predict[start_idx:end_idx]
        curr_inputs = inputs[start_idx:end_idx]
        if len(curr_frames) == 0:
            continue
        assert (predict[start_idx:end_idx] >= 0).all(), "predict contains negative values"
        plt.figure(figsize=(10, 3))
        plt.plot(curr_frames, curr_expect, label=f'expect {filetype}', alpha=0.8)
        plt.plot(curr_frames, curr_predict, label=f'predict {filetype}', alpha=0.8)
        plt.plot(curr_frames, curr_inputs, label=f'input {filetype}', alpha=0.8)
        plt.xlabel('frame')
        plt.ylabel('probability')
        plt.title(f"{filetype} of {filename} (Frames {start_idx}-{end_idx})")
        plt.legend()
        plt.tight_layout()
        
        plt.savefig(os.path.join(file_dir, f"{start_idx:05d}_{end_idx:05d}.png"), dpi=150)
        plt.close()
def frame2tick(frame, beat:list, n_ticks):
    lo, hi = 0, len(beat)
    while lo < hi:
        mid = (lo + hi) // 2
        if beat[mid]['frame'] < frame:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(beat) and beat[lo]['frame'] == frame:
        prev_beat = next_beat = beat[lo]
    else:
        next_beat = beat[lo] if lo < len(beat) else beat[-1]
        prev_beat = beat[lo-1] if lo > 0 else beat[0]
    prev_tick = prev_beat['tick']
    next_tick = next_beat['tick']
    prev_frame = prev_beat['frame']
    next_frame = next_beat['frame']
    if next_tick != prev_tick:
        tick = prev_tick + (frame - prev_frame) * (next_tick - prev_tick) / (next_frame - prev_frame)
    else:
        tick = prev_tick
    tick_idx = int(round(tick))
    tick_idx = max(0, min(n_ticks - 1, tick_idx))
    return tick_idx
# Iterate through all .pt files in the directory
for file_path in result_dir.glob('*/*.pt'):
    data:torch.Tensor = torch.load(file_path)
    # filename = os.path.splitext(file_path)[0].split('_')[1]
    filename = os.path.split(os.path.splitext(file_path)[0])[1]
    source = os.path.split(os.path.split(os.path.splitext(file_path)[0])[0])[1]
    if source != "test":
        continue
    print(f"Loading: {filename} (from {source} set)")
    
    with open(os.path.join(args.note_posteriorgram_dir, f"{filename}.pkl"), 'rb') as f:
        posteriorgram = pickle.load(f)
    beat = np.load(os.path.join(args.beat_posteriorgram_dir, f"{filename}.npy"))
    beat_tensor = torch.from_numpy(beat).float().unsqueeze(0)
    
    target_length = (beat_tensor.shape[2] * beat_frame_rate[1] * note_frame_rate[0]) / (beat_frame_rate[0] * note_frame_rate[1])
    target_length = int(round(target_length))
    beat_tensor_aligned = F.interpolate(
        beat_tensor, 
        size=(int(target_length),), 
        mode='linear', 
        align_corners=False
    )

    beat_tensor_aligned = beat_tensor_aligned.squeeze(0)
    if beat_tensor_aligned.shape[1] != len(posteriorgram[filename]):
        diff = len(posteriorgram[filename]) - beat_tensor_aligned.shape[1]
        if diff > 0:
            beat_tensor_aligned = F.pad(beat_tensor_aligned, (0, diff,0,0))
        else:
            beat_tensor_aligned = beat_tensor_aligned[:, :len(posteriorgram[filename])]
    beat_tensor_aligned = beat_tensor_aligned.permute(1, 0)
    input_onset = torch.from_numpy(np.array([x[-1][0] for x in posteriorgram[filename]]))
    input_silence = torch.from_numpy(np.array([x[-1][1] for x in posteriorgram[filename]]))
    input_beat = beat_tensor_aligned[:, 0]
    input_downbeat = beat_tensor_aligned[:, 1]
    posteriorgram = np.array([x[-1][-48:] for x in posteriorgram[filename]])
    posteriorgram = torch.from_numpy(posteriorgram)
    
    # Process the loaded data here
    data = data.squeeze(dim=0)
    isonset = False
    onset_frame = 0
    onsetNote = []
    notes = []
    beatTime = []
    downbeatTime = []
    haveOnset = False
    haveOffset = False
    id = 0
    expect_table_path = f"./expect_prob_table/{filename}.npy"
    expect_table = np.load(expect_table_path, allow_pickle=False)
    frames = np.arange(expect_table.shape[0])
    expect_onset = expect_table[:, 0]
    # print( torch.exp(input_onset).max(), torch.exp(input_onset).min())
    draw_compare(filename, "onset", expect_onset, torch.sigmoid(data[:, 0]), torch.sigmoid(input_onset))

    expect_silence = expect_table[:, 1]
    draw_compare(filename, "silence", expect_silence, torch.sigmoid(data[:, 1]), torch.sigmoid(input_silence))
    expect_beat = expect_table[:, 2]
    draw_compare(filename, "beat", expect_beat, torch.sigmoid(data[:, 2]), torch.sigmoid(input_beat))
    expect_downbeat = expect_table[:, 3]
    draw_compare(filename, "downbeat", expect_downbeat, torch.sigmoid(data[:, 3]), torch.sigmoid(input_downbeat))
    
    for frame, row in enumerate(data):
        
        if torch.sigmoid(row[0]).item() > threshold['onset']:
            prev = torch.sigmoid(data[frame-1][0]).item() if frame > 0 else -1.0
            nxt = torch.sigmoid(data[frame+1][0]).item() if frame < data.shape[0]-1 else -1.0
            if torch.sigmoid(row[0]).item() > prev and torch.sigmoid(row[0]).item() > nxt:
                # print(torch.sigmoid(row[0]).item())
                if isonset:
                    duration_frame = frame-onset_frame
                    if duration_frame>0:
                        haveOffset = True
                        isonset = False
                        pitch = stats.mode(onsetNote, keepdims=False)[0]
                        onsetNote.clear()
                        notes.append({
                            "id": id, 
                            "onset":onset_frame,
                            "offset": frame-1,
                            "pitch": noteid2str(pitch),
                            "channel": 0,
                            "voice": 0,
                            "label": '-',
                        })
                        id += 1
                haveOnset = True
                isonset = True
                onset_frame = frame
                onsetNote.append(torch.argmax(posteriorgram[frame]).item()+36)
                
        if isonset and torch.sigmoid(row[1]).item() > threshold["silence"]: #offset
            duration_frame = frame-onset_frame
            if duration_frame>0:
                haveOffset = True
                isonset = False
                pitch = stats.mode(onsetNote, keepdims=False)[0]
                onsetNote.clear()
                notes.append({
                    "id": id, 
                    "onset":onset_frame,
                    "offset": frame-1,
                    "pitch": noteid2str(pitch),
                    "channel": 0,
                    "voice": 0,
                    "label": '-',
                })
                id += 1
        cur = torch.sigmoid(row[2]).item()
        if cur > threshold['beat']:
            prev = torch.sigmoid(data[frame-1][2]).item() if frame > 0 else -1.0
            nxt = torch.sigmoid(data[frame+1][2]).item() if frame < data.shape[0]-1 else -1.0
            if cur > prev and cur > nxt:
                beatTime.append(frame)
        cur = torch.sigmoid(row[3]).item()
        if cur >= threshold['downbeat'] :
            prev = torch.sigmoid(data[frame-1][2]).item() if frame > 0 else -1.0
            nxt = torch.sigmoid(data[frame+1][2]).item() if frame < data.shape[0]-1 else -1.0
            if cur > prev and cur > nxt and frame in beatTime:
                downbeatTime.append(frame)
    if isonset:
        duration_frame = data.shape[0]-onset_frame+1
        if duration_frame>0:
            haveOffset = True
            isonset = False
            pitch = stats.mode(onsetNote, keepdims=False)[0]
            onsetNote.clear()
            notes.append({
                "id": id, 
                "onset":onset_frame,
                "offset": data.shape[0]-1,
                "pitch": noteid2str(pitch),
                "channel": 0,
                "voice": 0,
                "label": '-',
            })
            id += 1
    
    if not haveOnset:
        print("don't have onset in this result")
        error_count += 1
        continue
    elif not haveOffset:
        print("don't have offset in this result")
        error_count += 1
        continue
    elif len(notes) == 0:
        error_count += 1
        continue
    beat_duration = [] # in second
    downbeat_duration = []
    downbeat_indices = []
    barbeat = []
    tol = 1e-3
    for d in downbeatTime:
        idxs = [i for i, b in enumerate(beatTime) if b == d]
        downbeat_indices.append(idxs)
    downbeat_flat = sorted({i for lst in downbeat_indices for i in lst})
    average_duration = (beatTime[-1] - beatTime[0])/len(beatTime)
    framepertick = (average_duration * 4)/(note_per_beat* TPQN)
    bpm = (60*spf[1])/(average_duration*spf[0])
    
    for i, b in enumerate(beatTime[1:]):
        beat_duration.append((b-beatTime[i]) / framepertick)
    for i, b in enumerate(downbeatTime[1:]):
        downbeat_duration.append((b-downbeatTime[i]) / framepertick)
    for i, b in enumerate(downbeat_flat):
        barbeat.append(b-downbeat_flat[i])
    
    os.makedirs(f"./result_qpr_cnn/{source}", exist_ok=True)
    with open(f"./result_qpr_cnn/{source}/{filename}_qpr.txt", 'w+') as f:
        f.write(f"# TPQN\t{TPQN}\n")
        f.write(f"# Instr\t0\t81\tGM-81\n")
        f.write(f"# Meter\t0\t4\t4\t1920\n")
        f.write(f"# SPQN\t0\t{60/bpm:6f}\t{bpm:6f}\n")
        for note in notes:
            f.write(f"{note['id']}\t{note['onset']/framepertick}\t{note['offset']/framepertick}\t{note['pitch']}\t{note['channel']}\t{note['voice']}\t{note['label']}\n")
    # baseline_threshold = 0.32
    # answer_onset_frame = np.array([idx*spf[0]/spf[1] for idx, onset_prob in enumerate(expect_onset) if onset_prob], dtype=np.float32)
    # baselinse_onset_frame = np.array([idx*spf[0]/spf[1] for idx, onset_prob in enumerate(input_onset) if torch.sigmoid(onset_prob).item()>=baseline_threshold], dtype=np.float32)
    # predict_onset_frame = np.array([note['onset']*spf[0]/spf[1] for note in notes], dtype=np.float32)
    
    # f_measure = mir_eval.onset.f_measure(answer_onset_frame,predict_onset_frame, 0.5)
    # baseline_f_measure = mir_eval.onset.f_measure(answer_onset_frame, baselinse_onset_frame, 0.5)
    expect_intervals = []
    expect_pitches = []
    isonset = 0
    onset_time = 0
    onsetNote = []
    
    for frame, expect_row in enumerate(expect_table):
        if expect_row[0] >= 1:
            if isonset == 1:
                pitch = stats.mode(onsetNote, keepdims=False)[0]
                onsetNote.clear()
                expect_intervals.append([onset_time*spf[0]/spf[1], frame*spf[0]/spf[1]])
                expect_pitches.append(pitch2hz(pitch))
            isonset = 1
            onset_time = frame
            # print(np.argmax(expect_row[4:]))
            # print(expect_row[4:])
            onsetNote.append(np.argmax(expect_row[4:])+36)
            # print(noteid2str(onsetNote))
            # print(onsetNote)
        elif expect_row[1] >= 1 and isonset==1:
            isonset = 0
            pitch = stats.mode(onsetNote, keepdims=False)[0]
            onsetNote.clear()
            expect_intervals.append([onset_time*spf[0]/spf[1], frame*spf[0]/spf[1]])
            expect_pitches.append(pitch2hz(pitch))
    if isonset==1:
        expect_intervals.append([onset_time*spf[0]/spf[1], expect_table.shape[0]*spf[0]/spf[1]])
        pitch = stats.mode(onsetNote, keepdims=False)[0]
        onsetNote.clear()
        expect_pitches.append(pitch2hz(pitch))
    expect_intervals = np.array(expect_intervals, dtype=float)
    expect_pitches = np.array(expect_pitches, dtype=float)
    # print(expect_intervals.shape)
    # keep only notes where onset < offset
    predict_intervals = np.array([[note['onset']*spf[0]/spf[1], note['offset']*spf[0]/spf[1]] for note in notes if note['onset'] < note['offset']], dtype=float)
    predict_pitches = np.array([pitch2hz(str2noteid(note['pitch'])) for note in notes if note['onset'] < note['offset']], dtype=float)

    # Calculate matches for debugging (Ignoring pitch to check timing, then checking pitch error)
    matching = mir_eval.transcription.match_notes(expect_intervals, expect_pitches, predict_intervals, predict_pitches, onset_tolerance=0.05, pitch_tolerance=10000.0)
    
    print(f"Matched notes (ignoring pitch tolerance): {len(matching)} / {len(expect_intervals)} (Ref)")
    diffs = []
    print("--- Pitch Error Analysis (Sample of matches) ---")
    for i, (ref_idx, est_idx) in enumerate(matching[:10]): 
        ref_p = hz2pitch(expect_pitches[ref_idx])
        est_p = hz2pitch(predict_pitches[est_idx])
        diff = est_p - ref_p
        diffs.append(diff)
        print(f"Match {i}: Ref {ref_p:.1f} vs Est {est_p:.1f} (Diff: {diff:.1f})")
    
    if len(matching) > 0:
        print(f"Median Pitch Difference: {np.median(np.array(diffs)):.2f}")

    print( f"len: ref: {len(expect_intervals)}, est: {len(predict_intervals)}")
    # print(predict_intervals.shape)
    
    baseline_intervals = []
    baseline_pitches = []
    df = pd.read_csv(f"./baseline_result/{filename}.csv")
    for frame, row in df.iterrows():
        baseline_intervals.append([row["onset"], row["offset"]])
        baseline_pitches.append(pitch2hz(row["pitch"]))
    baseline_intervals = np.array(baseline_intervals)
    baseline_pitches = np.array(baseline_pitches)
    
    
    matching = mir_eval.transcription.match_notes(expect_intervals, expect_pitches, baseline_intervals, baseline_pitches, onset_tolerance=0.05, pitch_tolerance=10000.0)
    
    print(f"Matched notes (ignoring pitch tolerance): {len(matching)} / {len(expect_intervals)} (Ref)")
    baseline_diffs = []
    print("--- Pitch Error Analysis (Sample of matches) ---")
    for i, (ref_idx, est_idx) in enumerate(matching[:10]): 
        ref_p = hz2pitch(expect_pitches[ref_idx])
        est_p = hz2pitch(predict_pitches[est_idx])
        diff = est_p - ref_p
        baseline_diffs.append(diff)
        print(f"[baseline] Match {i}: Ref {ref_p:.1f} vs Est {est_p:.1f} (Diff: {diff:.1f})")
    
    if len(diffs) > 0:
        print(f"[baseline] Median Pitch Difference: {np.median(np.array(baseline_diffs)):.2f}")

    print( f"[baseline] len: ref: {len(expect_intervals)}, est: {len(predict_intervals)}")
    # print(expect_pitches, end='\n\n')
    # print(baseline_pitches)
    baseline_eval = mir_eval.transcription.evaluate(expect_intervals, expect_pitches, baseline_intervals, baseline_pitches)
    # print(expect_intervals.shape, expect_pitches.shape)
    predict_eval = dict(mir_eval.transcription.evaluate(expect_intervals, expect_pitches, predict_intervals, predict_pitches))
    # print(predict_eval)
    # Accumulate metrics
    if 'metrics' not in globals():
        metrics = {
            'baseline_onset_f': [],
            'baseline_f_no_offset': [],
            'baseline_len_diff':[],
            'predict_onset_f': [],
            'predict_f_no_offset': [],
            'predict_len_diff':[],
        }
    if source == "test":
        metrics['baseline_len_diff'].append(baseline_diffs)
        metrics['predict_len_diff'].append(diffs)
        metrics['baseline_onset_f'].append(baseline_eval['Onset_F-measure'])
        metrics['baseline_f_no_offset'].append(baseline_eval['F-measure_no_offset'])
        metrics['predict_onset_f'].append(predict_eval['Onset_F-measure'])
        metrics['predict_f_no_offset'].append(predict_eval['F-measure_no_offset'])
    
    print(f"baseline Onset_F-measure: {baseline_eval['Onset_F-measure']}")
    print(f"baseline F-measure_no_offset: {baseline_eval['F-measure_no_offset']}")
    
    print(f"predict Onset_F-measure: {predict_eval['Onset_F-measure']}")
    print(f"predict F-measure_no_offset: {predict_eval['F-measure_no_offset']}")

# Print averages after the loop
if 'metrics' in globals() and len(metrics['baseline_onset_f']) > 0:
    print("\n" + "="*50)
    print("AVERAGE METRICS ACROSS TEST FILES:")
    print("="*50)
    print(f"Baseline Onset_F-measure (avg): {np.mean(metrics['baseline_onset_f']):.4f}")
    print(f"Baseline F-measure_no_offset (avg): {np.mean(metrics['baseline_f_no_offset']):.4f}")
    # print(f"Baseline len of notes diff (avg): {np.mean(metrics['baseline_len_diff']):.4f}")
    print(f"Predict Onset_F-measure (avg): {np.mean(metrics['predict_onset_f']):.4f}")
    print(f"Predict F-measure_no_offset (avg): {np.mean(metrics['predict_f_no_offset']):.4f}")
    # print(f"Predict len of notes diff (avg): {np.mean(metrics['predict_len_diff']):.4f}")
    print("="*50)
    # print(baseline_eval, predict_eval)
print(error_count)