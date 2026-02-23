#!/usr/bin/env python3
"""Generate beat annotations for all audio files under `JBM/audio` using
the `beat_this` package and save them into `./beat/`.

Usage examples:
  python get_beat_info.py                 # uses defaults
  python get_beat_info.py -i JBM/audio -o beat --gpu 0 --model final0

The script will preserve the directory structure of the input directory when
writing files to the output directory and will save files with the `.beats`
format expected by `beat_this` utilities.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

sys.path.insert(0, "beat_this")

from tqdm import tqdm

from beat_this.inference import File2Beats
from beat_this.utils import save_beat_tsv


DEFAULT_INPUT = Path("JBM/audio")
DEFAULT_OUTPUT = Path("beat")


def find_audio_files(root: Path, exts=None) -> Iterable[Path]:
	if exts is None:
		exts = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".aiff", ".aif"}
	for p in root.rglob("*"):
		if p.is_file() and p.suffix.lower() in exts:
			yield p


def process_all(
	input_dir: Path,
	output_dir: Path,
	device: str = "cpu",
	model: str | None = "final0",
	skip_existing: bool = False,
	touch_first: bool = False,
	float16: bool = False,
	dbn: bool = False,
):
	file2beats = File2Beats(checkpoint_path=model, device=device, float16=float16, dbn=dbn)

	files = list(find_audio_files(input_dir))
	if not files:
		logging.info("No audio files found in %s", input_dir)
		return

	for audio_path in tqdm(files, desc="Processing audio files"):
		rel = audio_path.relative_to(input_dir)
		out_path = output_dir / rel.with_suffix(".beats")

		# create parent dir
		out_path.parent.mkdir(parents=True, exist_ok=True)

		lock_path = out_path.with_suffix(out_path.suffix + ".lock")
		if skip_existing and out_path.exists():
			logging.debug("Skipping existing: %s", out_path)
			continue
		if touch_first:
			# try to claim the file
			try:
				lock_path.touch(exist_ok=False)
			except FileExistsError:
				logging.debug("Another process claimed %s, skipping", out_path)
				continue

		try:
			beats, downbeats = file2beats(str(audio_path))
			save_beat_tsv(beats, downbeats, str(out_path))
			logging.info("Wrote %s", out_path)
		except KeyboardInterrupt:
			logging.warning("Interrupted while processing %s", audio_path)
			raise
		except Exception as exc:  # keep going on errors
			logging.exception("Failed processing %s: %s", audio_path, exc)
		finally:
			if lock_path.exists():
				try:
					lock_path.unlink()
				except Exception:
					pass


def build_argparser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description="Generate beat files from audio using beat_this")
	p.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="input audio directory")
	p.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="output beat directory")
	p.add_argument("--model", type=str, default="final0", help="beat_this checkpoint/model to use")
	p.add_argument("--gpu", type=int, default=None, help="GPU id to use (e.g., 0). Use -1 for CPU. If omitted, let PyTorch choose.)")
	p.add_argument("--skip-existing", action="store_true", help="skip files whose output already exists")
	p.add_argument("--touch-first", action="store_true", help="touch a lock file before processing (for distributed processing)")
	p.add_argument("--float16", action="store_true", help="use float16/autocast when available")
	p.add_argument("--dbn", action="store_true", help="use DBN postprocessing (requires madmom)")
	p.add_argument("--verbose", "-v", action="store_true", help="verbose logging")
	return p


def main() -> None:
	args = build_argparser().parse_args()
	logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")

	if args.gpu is None:
		device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
	else:
		device = "cpu" if args.gpu == -1 else f"cuda:{args.gpu}"

	logging.info("Input dir: %s", args.input)
	logging.info("Output dir: %s", args.output)
	logging.info("Device: %s", device)

	process_all(
		input_dir=args.input,
		output_dir=args.output,
		device=device,
		model=args.model,
		skip_existing=args.skip_existing,
		touch_first=args.touch_first,
		float16=args.float16,
		dbn=args.dbn,
	)


if __name__ == "__main__":
	main()
