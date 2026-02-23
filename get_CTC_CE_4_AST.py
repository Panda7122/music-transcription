import sys
import os
import argparse
from pathlib import Path
import yaml

sys.path.append('CECTC_baseline_APSIPA25')
from predictor import NoteLevelAST
from do_everything import predict_one_song


def find_audio_files(audio_dir):
	exts = ('*.wav', '*.mp3', '*.m4a', '*.flac', '*.mp4')
	files = []
	for e in exts:
		files.extend(sorted(Path(audio_dir).glob(e)))
	return files


def main(args):
	audio_dir = Path(args.audio_dir)
	output_dir = Path(args.output_dir)
	raw_dir = Path(args.raw_output_dir) if args.raw_output_dir is not None else None

	output_dir.mkdir(parents=True, exist_ok=True)
	if raw_dir is not None:
		raw_dir.mkdir(parents=True, exist_ok=True)

	# Read inference yaml
	with open(args.yaml_path, 'r') as f:
		inference_kwargs = yaml.load(f, Loader=yaml.FullLoader)

	# Prepare predictor (load model)
	device = args.device
	predictor = NoteLevelAST(network_file=inference_kwargs["network_file"], network_class_name=inference_kwargs["network_class_name"], device=device, model_path=args.model_path)

	audio_files = find_audio_files(audio_dir)
	if len(audio_files) == 0:
		print(f'No audio files found in {audio_dir}')
		return

	failed = []
	processed = []

	for audio_path in audio_files:
		try:
			song_id = audio_path.stem
			midi_out = output_dir / (song_id + '.mid')
			raw_out = None
			if raw_dir is not None:
				raw_out = raw_dir / (song_id + '.pkl')

			if args.only_logits:
				# Ensure we have a place to save raw logits
				if raw_out is None:
					default_raw = output_dir.parent / 'raw_logits'
					default_raw.mkdir(parents=True, exist_ok=True)
					raw_out = default_raw / (song_id + '.pkl')
				print(f'Processing {audio_path} -> raw logits {raw_out}')
				results = {}
				# Skip writing MIDI, force raw logits
				predict_one_song(predictor, inference_kwargs, str(audio_path), song_id, results, midi_output_path=None, raw_output_path=str(raw_out), return_pitch_logit=True, device=device)
			else:
				print(f'Processing {audio_path} -> {midi_out}')
				results = {}
				# predict_one_song will write midi if inference_kwargs['tomidi'] True
				predict_one_song(predictor, inference_kwargs, str(audio_path), song_id, results, midi_output_path=str(midi_out), raw_output_path=(str(raw_out) if raw_out is not None else None), return_pitch_logit=args.return_pitch_logit, device=device)

			processed.append(str(audio_path))

		except Exception as e:
			print(f'Failed to process {audio_path}: {e}')
			failed.append((str(audio_path), str(e)))

	print('\nSummary:')
	print(f'  Processed: {len(processed)} files')
	if len(failed) > 0:
		print(f'  Failed: {len(failed)} files')
		for p, e in failed:
			print(f'    - {p}: {e}')


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Batch inference using CECTC_baseline_APSIPA25')
	parser.add_argument('--audio_dir', default='./JBM/audio', help='Directory with input audio files')
	parser.add_argument('--output_dir', default='./JBM/output_midi', help='Directory to write MIDI outputs')
	parser.add_argument('--raw_output_dir', default=None, help='Directory to write raw frame outputs (pickle). Optional')
	parser.add_argument('--only_logits', action='store_true', help='If set, do not write MIDI and only save raw logits for each song')
	parser.add_argument('--yaml_path', default='CECTC_baseline_APSIPA25/configs/inference_jbm.yaml', help='Path to inference yaml')
	parser.add_argument('--model_path', default='CECTC_baseline_APSIPA25/models/jbm555_80', help='Path to model checkpoint')
	parser.add_argument('--device', default='cuda:0', help='Device string e.g., cpu or cuda:0')
	parser.add_argument('--return_pitch_logit', action='store_true', help='If set, save raw pitch logits in raw_output_dir')

	args = parser.parse_args()

	main(args)



