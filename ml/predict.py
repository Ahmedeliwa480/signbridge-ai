"""Recognise a sign from a video file, from the command line.

    python ml/predict.py --video clip.mp4 --top 3
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "services", "api"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    from inference import SignRecognizer
    from video import landmarks_from_video

    frames = landmarks_from_video(args.video)
    if not frames:
        raise SystemExit("no pose or hands found in this video")
    print(json.dumps(SignRecognizer().recognize(frames, top_k=args.top), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
