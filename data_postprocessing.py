import os
import torch
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mir_eval
import math
from scipy import stats
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
# Directory containing .pt files
parser = argparse.ArgumentParser(description='post processing argument')
parser.add_argument('--result_dir', default="./result/", help='result of model')
parser.add_argument('--eval_dir', default="./eval/", help='eval output path')
parser.add_argument('--note_posteriorgram_dir', default="./raw_logits/", help='model input note posteriorgram')
parser.add_argument('--beat_posteriorgram_dir', default="./beat_prob/", help='model input beat posteriorgram')
parser.add_argument('--expect_result_dir', default="./expect_prob_table/", help='expect output dir')
parser.add_argument('--onset_threshold', default=0.8, type=float, help='onset threshold')
parser.add_argument('--silence_threshold', default=0.4, type=float, help='silence threshold')
parser.add_argument('--beat_threshold', default=0.6, type=float, help='beat threshold')
parser.add_argument('--downbeat_threshold', default=0.7, type=float, help='downbeat threshold')
args = parser.parse_args()
result_dir = Path(args.result_dir)
threshold = {
    "onset": args.onset_threshold,
    "silence":args.silence_threshold,
    "beat":args.beat_threshold,
    "downbeat":args.downbeat_threshold,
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
def draw_compare(filename:str, filetype:str, groundtruth:np.ndarray, predict:torch.Tensor, baseline:torch.Tensor, datatype):
    frames = np.arange(groundtruth.shape[0])
    eval_dir = os.path.join(args.eval_dir, datatype, filetype)
    file_dir = os.path.join(eval_dir, f"{filename}")
    predict = predict.cpu().numpy()
    baseline = baseline.cpu().numpy()
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(file_dir, exist_ok=True)
    gap = 1000
    for start_idx in range(0, groundtruth.shape[0], gap):
        end_idx = min(start_idx + gap, groundtruth.shape[0])
        curr_frames = frames[start_idx:end_idx]
        curr_groundtruth = groundtruth[start_idx:end_idx]
        curr_predict = predict[start_idx:end_idx]
        curr_baseline = baseline[start_idx:end_idx]
        if len(curr_frames) == 0:
            continue
        assert (predict[start_idx:end_idx] >= 0).all(), "predict contains negative values"
        plt.figure(figsize=(10, 3))
        plt.ylim(0, 1)
        plt.plot(curr_frames, curr_groundtruth, label=f'groundtruth {filetype}', alpha=0.8, linewidth=0.5)
        plt.plot(curr_frames, curr_predict, label=f'predict {filetype}', alpha=0.8, linewidth=0.5)
        plt.plot(curr_frames, curr_baseline, label=f'input {filetype}', alpha=0.8, linewidth=0.5)
        plt.xlabel('frame')
        plt.ylabel('probability')
        plt.title(f"{filetype} of {filename} (Frames {start_idx}-{end_idx})")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(file_dir, f"{start_idx:05d}_{end_idx:05d}.png"), dpi=150)
        plt.close()
        
def worker_draw_chunk(chunk_info, filename, filetype, eval_dir, file_dir, 
                      groundtruth, predict, baseline, 
                      groundtruth_ans, predict_ans, baseline_ans):
    start_idx, end_idx = chunk_info
    
    # plt.switch_backend('Agg')
    
    frames = np.arange(start_idx, end_idx)
    curr_gt = groundtruth[start_idx:end_idx]
    curr_pred = predict[start_idx:end_idx]
    curr_base = baseline[start_idx:end_idx]
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    data_list = [
        (axes[0], curr_gt, 'groundtruth', groundtruth_ans),
        (axes[1], curr_pred, 'predict', predict_ans),
        (axes[2], curr_base, 'baseline', baseline_ans)
    ]
    
    for ax, data, label, ans_list in data_list:
        ax.plot(frames, data, label=f'{label} {filetype}', alpha=0.8, linewidth=0.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel('frame')
        ax.set_ylabel(label)
        
        for ans in ans_list:
            if isinstance(ans, tuple):
                if ans[0] < end_idx and ans[1] > start_idx:
                    ax.axvspan(max(start_idx, ans[0]), min(end_idx, ans[1]), alpha=0.3, color='red')
                elif ans[0] >= end_idx:
                    break
            else:
                if start_idx <= ans < end_idx:
                    ax.axvline(x=ans, color='red', linestyle='--', alpha=0.5)
                elif ans >= end_idx:
                    break
        ax.legend(loc="upper right")

    fig.suptitle(f"{filetype} of {filename} (Frames {start_idx}-{end_idx})")
    fig.tight_layout()
    save_path = os.path.join(file_dir, f"{start_idx:05d}_{end_idx:05d}_compare.png")
    fig.savefig(save_path, dpi=120) 
    plt.close(fig)

def draw_subplot(filename:str, filetype:str, groundtruth:np.ndarray, predict:torch.Tensor, 
                           baseline:torch.Tensor, datatype, groundtruth_ans, predict_ans, baseline_ans):
    
    eval_dir = os.path.join(args.eval_dir, datatype, filetype)
    file_dir = os.path.join(eval_dir, f"{filename}")
    os.makedirs(file_dir, exist_ok=True)

    predict_np = predict.cpu().numpy()
    baseline_np = baseline.cpu().numpy()
    
    total_len = groundtruth.shape[0]
    gap = 1000
    chunks = [(i, min(i + gap, total_len)) for i in range(0, total_len, gap)]
    
    worker_fn = partial(
        worker_draw_chunk, 
        filename=filename, filetype=filetype, 
        eval_dir=eval_dir, file_dir=file_dir,
        groundtruth=groundtruth, predict=predict_np, baseline=baseline_np,
        groundtruth_ans=groundtruth_ans, predict_ans=predict_ans, baseline_ans=baseline_ans
    )

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        list(tqdm(executor.map(worker_fn, chunks), total=len(chunks), desc=f"Drawing {filename}[{filetype}]",position=1))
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
index = 1
progress_bar = tqdm(total=100, position=0)

for file_path in result_dir.glob('*/*.pt'):
    data:torch.Tensor = torch.load(file_path)
    # filename = os.path.splitext(file_path)[0].split('_')[1]
    filename = os.path.split(os.path.splitext(file_path)[0])[1]
    source = os.path.split(os.path.split(os.path.splitext(file_path)[0])[0])[1]
    # if source != "test":
    #     continue
    print(f"[{index}]Loading: {filename} (from {source} set)")
    index += 1
    progress_bar.reset()
    progress_bar.set_description("loading posteriorgram for beat and note")
    with open(os.path.join(args.note_posteriorgram_dir, f"{filename}.pkl"), 'rb') as f:
        posteriorgram = pickle.load(f)
    beat = np.load(os.path.join(args.beat_posteriorgram_dir, f"{filename}.npy"))
    beat_tensor = torch.from_numpy(beat).float().unsqueeze(0)
    progress_bar.update(5)
    progress_bar.set_description("interpolate the beat to note shape")
    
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
    progress_bar.update(5)
    input_onset = torch.from_numpy(np.array([x[-1][0] for x in posteriorgram[filename]]))
    input_silence = torch.from_numpy(np.array([x[-1][2] for x in posteriorgram[filename]]))
    input_beat = beat_tensor_aligned[:, 0]
    input_downbeat = beat_tensor_aligned[:, 1]
    posteriorgram = np.array([x[-1][-48-32:-32] for x in posteriorgram[filename]])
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
    progress_bar.set_description("drawing onset compare gram")
    sigmoided_data = torch.sigmoid(data)
    
    # print( torch.exp(input_onset).max(), torch.exp(input_onset).min())
    draw_compare(filename, "onset", expect_onset, sigmoided_data[:, 0], torch.sigmoid(input_onset),source)

    expect_silence = expect_table[:, 1]
    progress_bar.update(10)
    progress_bar.set_description("drawing silence compare gram")
    
    draw_compare(filename, "silence", expect_silence, sigmoided_data[:, 1], torch.sigmoid(input_silence),source)
    expect_beat = expect_table[:, 2]
    progress_bar.update(10)
    progress_bar.set_description("drawing beat compare gram")
    draw_compare(filename, "beat", expect_beat, sigmoided_data[:, 2], torch.sigmoid(input_beat),source)
    expect_downbeat = expect_table[:, 3]
    progress_bar.update(10)
    progress_bar.set_description("drawing downbeat compare gram")
    draw_compare(filename, "downbeat", expect_downbeat, sigmoided_data[:, 3], torch.sigmoid(input_downbeat),source)
    progress_bar.update(10)
    progress_bar.set_description("postprocess result")
    total_frame = data.shape[0]
    arg_max_posteriorgram = torch.argmax(posteriorgram, 1)
    analysis_data = {
        "ground_truth":{
            "onset":[],   
            "silence":[],   
            "beat":[],   
            "downbeat":[],   
        },
        "baseline":{
            "onset":[],   
            "silence":[],   
            "beat":[],   
            "downbeat":[],   
        },
        "predict":{
            "onset":[],   
            "silence":[],   
            "beat":[],   
            "downbeat":[],   
        },
    }
    for frame, isbeat in enumerate(expect_beat):
        if isbeat:
            analysis_data['ground_truth']['beat'].append(frame)
    for frame, isdownbeat in enumerate(expect_downbeat):
        if isdownbeat:
            analysis_data['ground_truth']['downbeat'].append(frame)
            
            
    for frame, isbeat in enumerate(torch.sigmoid(input_beat)):
        if isbeat:
            analysis_data['baseline']['beat'].append(frame)
    for frame, isdownbeat in enumerate(torch.sigmoid(input_downbeat)):
        if isdownbeat:
            analysis_data['baseline']['downbeat'].append(frame)
            
    for frame, row in enumerate(sigmoided_data):
        
        if row[0].item() > threshold['onset']:
            prev = sigmoided_data[frame-1][0].item() if frame > 0 else -1.0
            nxt = sigmoided_data[frame+1][0].item() if frame < sigmoided_data.shape[0]-1 else -1.0
            if row[0].item() > prev and row[0].item() > nxt:
                # print(torch.sigmoid(row[0]).item())
                if isonset:
                    duration_frame = frame-onset_frame
                    if duration_frame>0:
                        haveOffset = True
                        isonset = False
                        pitch = stats.mode(onsetNote, keepdims=False)[0]
                        onsetNote.clear()
                        analysis_data['predict']['onset'].append(onset_frame)
                        analysis_data['predict']['silence'].append((onset_frame,frame-1))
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
                onsetNote.append(arg_max_posteriorgram[frame].item()+36)
                
        if isonset and row[1].item() > threshold["silence"]: #offset
            duration_frame = frame-onset_frame
            if duration_frame>0:
                haveOffset = True
                isonset = False
                pitch = stats.mode(onsetNote, keepdims=False)[0]
                onsetNote.clear()
                analysis_data['predict']['onset'].append(onset_frame)
                analysis_data['predict']['silence'].append((onset_frame,frame-1))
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
        cur = row[2].item()
        if cur > threshold['beat']:
            prev = sigmoided_data[frame-1][2].item() if frame > 0 else -1.0
            nxt = sigmoided_data[frame+1][2].item() if frame < sigmoided_data.shape[0]-1 else -1.0
            if cur > prev and cur > nxt:
                analysis_data['predict']['beat'].append(frame)
                beatTime.append(frame)
        cur = row[3].item()
        if cur >= threshold['downbeat'] :
            prev = sigmoided_data[frame-1][2].item() if frame > 0 else -1.0
            nxt = sigmoided_data[frame+1][2].item() if frame < sigmoided_data.shape[0]-1 else -1.0
            if cur > prev and cur > nxt and frame in beatTime:
                analysis_data['predict']['downbeat'].append(frame)
                downbeatTime.append(frame)
        progress_bar.update(40/total_frame)
    # progress_bar.reset()
    # progress_bar.update(90)
    
    if isonset:
        duration_frame = data.shape[0]-onset_frame+1
        if duration_frame>0:
            haveOffset = True
            isonset = False
            pitch = stats.mode(onsetNote, keepdims=False)[0]
            onsetNote.clear()
            analysis_data['predict']['onset'].append(onset_frame)
            analysis_data['predict']['silence'].append((onset_frame,frame-1))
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
        tqdm.write("don't have onset in this result")
        error_count += 1
        continue
    elif not haveOffset:
        tqdm.write("don't have offset in this result")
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
    progress_bar.set_description("saving result")
    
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
    progress_bar.update(5)
    expect_intervals = []
    expect_pitches = []
    isonset = 0
    onset_time = 0
    onsetNote = []
    progress_bar.set_description("processing expect table and show information")
    
    for frame, expect_row in enumerate(expect_table):
        if expect_row[0] >= 1:
            if isonset == 1:
                pitch = stats.mode(onsetNote, keepdims=False)[0]
                onsetNote.clear()
                analysis_data['ground_truth']['onset'].append(onset_time)
                analysis_data['ground_truth']['silence'].append((onset_time,frame))
                expect_intervals.append([onset_time*spf[0]/spf[1], frame*spf[0]/spf[1]])
                expect_pitches.append(pitch2hz(pitch))
            isonset = 1
            onset_time = frame
            onsetNote.append(np.argmax(expect_row[4:])+36)
        elif expect_row[1] >= 1 and isonset==1:
            isonset = 0
            pitch = stats.mode(onsetNote, keepdims=False)[0]
            onsetNote.clear()
            analysis_data['ground_truth']['onset'].append(onset_time)
            analysis_data['ground_truth']['silence'].append((onset_time,frame))
            expect_intervals.append([onset_time*spf[0]/spf[1], frame*spf[0]/spf[1]])
            expect_pitches.append(pitch2hz(pitch))
    if isonset==1:
        analysis_data['ground_truth']['onset'].append(onset_time)
        analysis_data['ground_truth']['silence'].append((onset_time,expect_table.shape[0]))
        expect_intervals.append([onset_time*spf[0]/spf[1], expect_table.shape[0]*spf[0]/spf[1]])
        pitch = stats.mode(onsetNote, keepdims=False)[0]
        onsetNote.clear()
        expect_pitches.append(pitch2hz(pitch))
    expect_intervals = np.array(expect_intervals, dtype=float)
    expect_pitches = np.array(expect_pitches, dtype=float)
    # tqdm.write(expect_intervals.shape)
    # keep only notes where onset < offset
    predict_intervals = np.array([[note['onset']*spf[0]/spf[1], note['offset']*spf[0]/spf[1]] for note in notes if note['onset'] < note['offset']], dtype=float)
    predict_pitches = np.array([pitch2hz(str2noteid(note['pitch'])) for note in notes if note['onset'] < note['offset']], dtype=float)

    # Calculate matches for debugging (Ignoring pitch to check timing, then checking pitch error)
    matching = mir_eval.transcription.match_notes(expect_intervals, expect_pitches, predict_intervals, predict_pitches, onset_tolerance=0.05, pitch_tolerance=10000.0)
    
    tqdm.write(f"Matched notes (ignoring pitch tolerance): {len(matching)} / {len(expect_intervals)} (Ref)")
    diffs = []
    tqdm.write("--- Predict Pitch Error Analysis (Sample of matches) ---")
    try:
        for i, (ref_idx, est_idx) in enumerate(matching[:10]): 
            ref_p = hz2pitch(expect_pitches[ref_idx])
            est_p = hz2pitch(predict_pitches[est_idx])
            diff = est_p - ref_p
            diffs.append(diff)
            tqdm.write(f"Match {i}: Ref {ref_p:.1f} vs Est {est_p:.1f} (Diff: {diff:.1f})")
        if len(matching) > 0:
            tqdm.write(f"Median Pitch Difference: {np.median(np.array(diffs)):.2f}")
    except Exception as e:
        tqdm.write(f"Error in predict analysis: {e}")

    tqdm.write( f"len: ref: {len(expect_intervals)}, est: {len(predict_intervals)}")
    # tqdm.write(predict_intervals.shape)
    
    baseline_intervals = []
    baseline_pitches = []
    df = pd.read_csv(f"./baseline_result/{filename}.csv")
    for frame, row in df.iterrows():
        analysis_data['baseline']['onset'].append(row["onset"]*spf[1]/spf[0])
        analysis_data['baseline']['silence'].append((row["onset"]*spf[1]/spf[0],row["offset"]*spf[1]/spf[0]))
        baseline_intervals.append([row["onset"], row["offset"]])
        baseline_pitches.append(pitch2hz(row["pitch"]))
    baseline_intervals = np.array(baseline_intervals)
    baseline_pitches = np.array(baseline_pitches)
    
    
    matching = mir_eval.transcription.match_notes(expect_intervals, expect_pitches, baseline_intervals, baseline_pitches, onset_tolerance=0.05, pitch_tolerance=10000.0)
    
    tqdm.write(f"Matched notes (ignoring pitch tolerance): {len(matching)} / {len(expect_intervals)} (Ref)")
    baseline_diffs = []
    tqdm.write("--- Baseline Pitch Error Analysis (Sample of matches) ---")
    try:
        for i, (ref_idx, est_idx) in enumerate(matching[:10]): 
            ref_p = hz2pitch(expect_pitches[ref_idx])
            est_p = hz2pitch(baseline_pitches[est_idx])
            diff = est_p - ref_p
            baseline_diffs.append(diff)
            tqdm.write(f"[baseline] Match {i}: Ref {ref_p:.1f} vs Est {est_p:.1f} (Diff: {diff:.1f})")
    
        if len(diffs) > 0:
            tqdm.write(f"[baseline] Median Pitch Difference: {np.median(np.array(baseline_diffs)):.2f}")
    except Exception as e:
        tqdm.write(f"Error in baseline analysis: {e}")
        
    tqdm.write( f"[baseline] len: ref: {len(expect_intervals)}, est: {len(predict_intervals)}")
    baseline_eval = mir_eval.transcription.evaluate(expect_intervals, expect_pitches, baseline_intervals, baseline_pitches)
    predict_eval = dict(mir_eval.transcription.evaluate(expect_intervals, expect_pitches, predict_intervals, predict_pitches))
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
    
    color = '\033[92m' if baseline_eval['Onset_F-measure'] > predict_eval['Onset_F-measure'] else '\033[91m'
    reset = '\033[0m'
    tqdm.write(f"baseline Onset_F-measure(COn F1-score): {color}{baseline_eval['Onset_F-measure']}{reset}")
    color = '\033[92m' if baseline_eval['F-measure_no_offset'] > predict_eval['F-measure_no_offset'] else '\033[91m'
    tqdm.write(f"baseline F-measure_no_offset(COnP F1-score): {color}{baseline_eval['F-measure_no_offset']}{reset}")
    
    color = '\033[92m' if baseline_eval['Onset_F-measure'] <= predict_eval['Onset_F-measure'] else '\033[91m'
    tqdm.write(f"predict Onset_F-measure(COn F1-score): {color}{predict_eval['Onset_F-measure']}{reset}")
    color = '\033[92m' if baseline_eval['F-measure_no_offset'] <= predict_eval['F-measure_no_offset'] else '\033[91m'
    tqdm.write(f"predict F-measure_no_offset(COnP F1-score): {color}{predict_eval['F-measure_no_offset']}{reset}")
    result_save_dir = os.path.join(args.eval_dir, source, "result")
    os.makedirs(result_save_dir, exist_ok=True)
    result_save_path = os.path.join(result_save_dir, f"{filename}.txt")
    with open(result_save_path, "w") as f:
        f.write(f"baseline COn F1-score: {baseline_eval['Onset_F-measure']}\n")
        f.write(f"baseline COnP F1-score: {baseline_eval['F-measure_no_offset']}\n")
        f.write(f"================================\n")
        f.write(f"predict COn F1-score: {predict_eval['Onset_F-measure']}\n")
        f.write(f"predict COnP F1-score: {predict_eval['F-measure_no_offset']}\n")
    
    draw_subplot(filename, "onset", expect_onset, sigmoided_data[:, 0], torch.sigmoid(input_onset),source, 
                 analysis_data['ground_truth']['onset'], analysis_data['predict']['onset'], analysis_data['baseline']['onset'])
    draw_subplot(filename, "silence", expect_silence, sigmoided_data[:, 1], torch.sigmoid(input_silence),source, 
                 analysis_data['ground_truth']['silence'], analysis_data['predict']['silence'], analysis_data['baseline']['silence'])
    draw_subplot(filename, "beat", expect_beat, sigmoided_data[:, 2], torch.sigmoid(input_beat),source, 
                 analysis_data['ground_truth']['beat'], analysis_data['predict']['beat'], analysis_data['baseline']['beat'])
    
    
    draw_subplot(filename, "downbeat", expect_downbeat, sigmoided_data[:, 3], torch.sigmoid(input_downbeat),source, 
                 analysis_data['ground_truth']['downbeat'], analysis_data['predict']['downbeat'], analysis_data['baseline']['downbeat'])
    progress_bar.set_description("done")
    if progress_bar.n > 95:
        progress_bar.update(100-progress_bar.n)
    else:   
        progress_bar.update(5)
# tqdm.write averages after the loop
if 'metrics' in globals() and len(metrics['baseline_onset_f']) > 0:
    tqdm.write("\n" + "="*50)
    tqdm.write("AVERAGE METRICS ACROSS TEST FILES:")
    tqdm.write("="*50)
    tqdm.write(f"Baseline Onset_F-measure(COn F1-score) (avg): {np.mean(metrics['baseline_onset_f']):.4f}")
    tqdm.write(f"Baseline F-measure_no_offset(COnP F1-score) (avg): {np.mean(metrics['baseline_f_no_offset']):.4f}")
    # tqdm.write(f"Baseline len of notes diff (avg): {np.mean(metrics['baseline_len_diff']):.4f}")
    tqdm.write(f"Predict Onset_F-measure(COn F1-score) (avg): {np.mean(metrics['predict_onset_f']):.4f}")
    tqdm.write(f"Predict F-measure_no_offset(COnP F1-score) (avg): {np.mean(metrics['predict_f_no_offset']):.4f}")
    # tqdm.write(f"Predict len of notes diff (avg): {np.mean(metrics['predict_len_diff']):.4f}")
    tqdm.write("="*50)
    
    # Save summary to file
    summary_path = os.path.join(args.eval_dir, "result.txt")
    with open(summary_path, "w") as f:
        f.write("="*50 + "\n")
        f.write("AVERAGE METRICS ACROSS TEST FILES:\n")
        f.write("="*50 + "\n")
        f.write(f"Baseline Onset_F-measure(COn F1-score) (avg): {np.mean(metrics['baseline_onset_f']):.4f}\n")
        f.write(f"Baseline F-measure_no_offset(COnP F1-score) (avg): {np.mean(metrics['baseline_f_no_offset']):.4f}\n")
        f.write(f"Predict Onset_F-measure(COn F1-score) (avg): {np.mean(metrics['predict_onset_f']):.4f}\n")
        f.write(f"Predict F-measure_no_offset(COnP F1-score) (avg): {np.mean(metrics['predict_f_no_offset']):.4f}\n")
        f.write("="*50 + "\n")
    # tqdm.write(baseline_eval, predict_eval)
tqdm.write(f"numbers of error data: {error_count}")

"""
TODO
f1 score拿去validation
# 調threshold參數(V)
# 把baseline postprocess result concat 到 model input(V)
# training set, test set for postprocessing(V)

把postprocess後的onset silence beat downbeat（1/0） 
"""