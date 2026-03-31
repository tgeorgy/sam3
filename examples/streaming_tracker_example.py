"""
Example: streaming video tracking with SAM 3.1.

Reads frames from an MP4 (or any OpenCV-readable source) one by one and
tracks objects matching a text prompt in real time.  Demonstrates:

- Spawn zones: only accept new tracks from the left 20 % of the frame.
- End zones: finish tracks that reach the right 20 % of the frame.
- Keep-alive: hold tracks for 15 frames after the detector loses them.

Run:
    python examples/streaming_tracker_example.py \
        --video  path/to/video.mp4 \
        --prompt "person" \
        --checkpoint path/to/sam3.1.pt \
        [--device cuda]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Add repo root to path so we can import streaming_tracker
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streaming_tracker import FrameResult, StreamingTracker


def draw_result(frame_bgr: np.ndarray, result: FrameResult) -> np.ndarray:
    """Overlay track boxes and IDs on a BGR frame."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    for track in result.active_tracks:
        x, y, bw, bh = track["box_xywh"]
        x1 = int(x * w)
        y1 = int(y * h)
        x2 = int((x + bw) * w)
        y2 = int((y + bh) * h)

        color = (0, 255, 0) if track["status"] == "active" else (0, 200, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"#{track['obj_id']} {track['score']:.2f} [{track['status']}]"
        cv2.putText(vis, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(
        vis,
        f"frame={result.frame_idx}  active={len(result.active_tracks)}",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    if result.finished_this_frame:
        cv2.putText(
            vis,
            f"finished: {result.finished_this_frame}",
            (8, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 128, 255),
            2,
        )

    return vis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--prompt", default="person", help="Text prompt for detection")
    parser.add_argument("--checkpoint", default=None, help="SAM3.1 checkpoint path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output", default=None, help="Optional path to save annotated video"
    )
    parser.add_argument("--max_frames", type=int, default=None)
    args = parser.parse_args()

    # ── Build predictor ────────────────────────────────────────────────
    print("Loading SAM 3.1 predictor …")
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=args.checkpoint,
    )

    # ── Build tracker ──────────────────────────────────────────────────
    tracker = StreamingTracker(
        predictor=predictor,
        text_prompt=args.prompt,
        # Objects may only enter from the left 20 % of the frame
        spawn_zones=[[0.0, 0.0, 0.20, 1.0]],
        # Tracks are finished when they reach the right 20 %
        end_zones=[[0.80, 0.0, 1.0, 1.0]],
        max_keep_alive=15,
        conf_threshold=0.5,
    )

    # ── Open video ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    print(f"Tracking '{args.prompt}' in {args.video} …")
    try:
        frame_count = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if args.max_frames and frame_count >= args.max_frames:
                break

            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            result = tracker.push_frame(pil)

            # Console summary
            if result.active_tracks:
                ids = [t["obj_id"] for t in result.active_tracks]
                print(f"  frame {result.frame_idx}: active={ids}", end="")
            if result.finished_this_frame:
                print(f"  finished={result.finished_this_frame}", end="")
            if result.dropped_this_frame:
                print(f"  dropped={result.dropped_this_frame}", end="")
            if result.active_tracks or result.finished_this_frame or result.dropped_this_frame:
                print()

            # Visualise
            vis = draw_result(bgr, result)
            cv2.imshow("StreamingTracker", vis)
            if writer:
                writer.write(vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_count += 1

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        tracker.close()

    print(f"Done. Processed {frame_count} frames.")
    print(f"Finished tracks total: {len(tracker._tracks)}")


if __name__ == "__main__":
    main()
