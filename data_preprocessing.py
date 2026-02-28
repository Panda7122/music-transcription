from tqdm import tqdm
import numpy
import pandas
def main():
    audio_list = []
    with open("JBM/list_ID_JBM3000_train.txt", 'r') as f:
        audio_list.extend([line for line in f.read().split('\n') if line.strip()])
    with open("JBM/list_ID_JBM3000_test.txt", 'r') as f:
        audio_list.extend([line for line in f.read().split('\n') if line.strip()])
    with open("JBM/list_ID_JBM3000_validation.txt", 'r') as f:
        audio_list.extend([line for line in f.read().split('\n') if line.strip()])
    meta_df = pandas.DataFrame(columns=["audio_id", "TPQN"] + [f"instr{i}" for i in range(16)] + [f"program{i}" for i in range(16)])
    for audio in tqdm(audio_list):
        ipr_filename = f"JBM/syncIpr_vocal_corr/{audio}_ipr.txt"
        qpr_filename = f"JBM/qpr_vocal_corr/{audio}_qpr.txt"
        data_filename = f"./preprocess_data/{audio}.csv"
        ipr = [line for line in open(ipr_filename, "r").read().split('\n') if line.strip()]
        qpr = [line for line in open(qpr_filename, "r").read().split('\n') if line.strip()]
        note_df = pandas.DataFrame(columns=["ID", "onset(ipr)", "offset(ipr)", "pitch(ipr)", "on_velocity",  "off_velocity",
                                       "onset(qpr)", "offset(qpr)", "pitch(qpr)", "key", "meter", "BPM", "channel", "voice"])
        TPQN = 480
        Instr = [0 for _ in range(16)]
        Program = [0 for _ in range(16)]
        Key = []
        Meter = []
        SPQN = []
        for line in qpr:
            if line[:2] == '//':
                continue
            if line[:2] == '# ':
                if line[2:].startswith('TPQN'):
                    TPQN = int(line.split('\t')[1])
                elif line[2:].startswith('Instr'):
                    Instr[int(line.split('\t')[1])] = int(line.split('\t')[2])
                elif line[2:].startswith("Key"):
                    parts = line.split('\t')
                    key = {
                        "tick": int(parts[1]),
                        "tone": f"{parts[2]} {parts[3]}"
                    }
                    Key.append(key)
                elif line[2:].startswith("Meter"):
                    meter = {
                        "tick": int(line.split('\t')[1]),
                        "signature": (int(line.split('\t')[2]), int(line.split('\t')[3]))
                    }
                    Meter.append(meter)
                elif line[2:].startswith("SPQN"):
                    spqn = {
                        "tick": int(line.split('\t')[1]),
                        "BPM": float(line.split('\t')[3])
                    }
                    SPQN.append(spqn)
            else:
                ID, onset, offset, pitch, channel, voice, label = line.split('\t')
                note_df.loc[len(note_df)] = [ID, "", "", 0, -1, -1, float(onset), float(offset), pitch, "", "", "", channel, voice]
        for line in ipr:
            if line[:2] == '//':
                continue
            if line[0] == '#':
                if line[1:].startswith("ProgramChange"):
                    data = line.split(' ')[1]
                    Program[int(data.split('\t')[2])] = int(line.split('\t')[1])
            else:
                ID, onset, offset, pitch, on_velocity, off_velocity, _ = line.split('\t')
                note_df.loc[note_df['ID'] == ID, 'onset(ipr)'] = float(onset)
                note_df.loc[note_df['ID'] == ID, 'offset(ipr)'] = float(offset)
                note_df.loc[note_df['ID'] == ID, 'pitch(ipr)'] = int(pitch)
                note_df.loc[note_df['ID'] == ID, 'Velocity'] = int(on_velocity)
        key_idx = 0
        meter_idx = 0
        SPQN_idx = 0
        for index, row in note_df.iterrows():
            onset = row['onset(qpr)']
            while Key[key_idx]['tick'] <= onset:
                key_idx += 1
                if key_idx >= len(Key):
                    break
            key_idx -= 1
            while Meter[meter_idx]['tick'] <= onset:
                meter_idx += 1
                if meter_idx >= len(Meter):
                    break
            meter_idx -= 1
            while SPQN[SPQN_idx]['tick'] <= onset:
                SPQN_idx += 1
                if SPQN_idx >= len(SPQN):
                    break
            SPQN_idx -= 1
            row['key'] = Key[key_idx]['tone']
            row['meter'] = Meter[meter_idx]['signature']
            row['BPM'] = SPQN[SPQN_idx]['BPM']
            note_df.loc[index] = row
        note_df.to_csv(data_filename, index=False)
        meta_df.loc[len(meta_df)] = [audio, TPQN]+Instr+Program
    meta_df.to_csv('./meta.csv', index=False)
if __name__ == '__main__':
    main()