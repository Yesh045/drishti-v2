"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          DRISHTI — Real-Time Violence Detection Demo                         ║
║          YOLOv11-Pose  +  ST-GCN  +  Telegram Alerts                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

Usage
    python drishti_demo.py --video path/to/video.mp4
    python drishti_demo.py --video path/to/video.mp4 --checkpoint drishti_stgcn_best.pth
    python drishti_demo.py --webcam 0                          # live webcam
    python drishti_demo.py --video test.mp4 --save output.avi  # save annotated video
    python drishti_demo.py --help
"""

# ─── stdlib ──────────────────────────────────────────────────────────────────
import sys
import time
import argparse
import threading
import warnings
from pathlib import Path
from collections import deque

warnings.filterwarnings("ignore", category=UserWarning)

# ─── third-party ─────────────────────────────────────────────────────────────
import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F

try:
    from ultralytics import YOLO
except ImportError:
    print("[FATAL] Ultralytics not installed.  pip install ultralytics")
    sys.exit(1)

try:
    from PIL import Image as PilImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("[WARN] Pillow not installed — GIF alerts disabled.  pip install Pillow")

# ─── local: import model classes directly from training script ───────────────
try:
    from drishti_train import DrishtiSTGCN, CocoGraph
except ImportError:
    print("[FATAL] Cannot import from drishti_train.py — make sure it's in the same folder.")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  ← edit these before running
# ══════════════════════════════════════════════════════════════════════════════

TELEGRAM_BOT_TOKEN  = "8322519664:AAGRUDbB2uIVIIoEzZGnK6YnvMwUvnGEfjc"           # e.g. "7123456789:AAF..."
TELEGRAM_CHAT_ID    = "5265679172"             # e.g. "-100123456789"

VIDEO_PATH          = "dataset/merged/test_videos/test_video.mp4"                # overridden by --video
MODEL_CHECKPOINT    = "models/drishti_stgcn_best.pth"        # overridden by --checkpoint
YOLO_MODEL_PATH     = "models/yolo11n-pose.pt"

# ── inference ─────────────────────────────────────────────────────────────────
WINDOW_SIZE         = 30          # frames fed to ST-GCN
STRIDE              = 1           # run inference every N new frames (1 = every frame)
CONF_THRESHOLD      = 0.30        # YOLO detection confidence
VIOLENCE_THRESHOLD  = 0.80        # softmax probability to declare violence

# ── smoothing ─────────────────────────────────────────────────────────────────
SMOOTH_WINDOW       = 8           # rolling-average over this many ST-GCN predictions
VIOLENCE_STREAK     = 10           # consecutive smoothed "violence" votes to trigger alert

# ── alerts ────────────────────────────────────────────────────────────────────
ALERT_COOLDOWN_SEC  = 30          # minimum seconds between Telegram messages (Telegram media rate-limit is strict)

# ── GIF evidence clip ─────────────────────────────────────────────────────────
GIF_FRAMES          = 40          # how many annotated frames to capture in the GIF
GIF_FPS             = 8           # playback speed of the GIF (frames per second)
GIF_MAX_WIDTH       = 480         # resize GIF width to keep file size small (px)

# ── display ───────────────────────────────────────────────────────────────────
FONT                = cv2.FONT_HERSHEY_DUPLEX
OVERLAY_ALPHA       = 0.55        # opacity of the status banner overlay


# ══════════════════════════════════════════════════════════════════════════════
#  GIF BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_gif(frames: list, gif_path: str) -> bool:
    """
    Convert a list of BGR numpy frames into an animated GIF.

    Steps:
        1. Resize each frame to GIF_MAX_WIDTH (keeps aspect ratio).
        2. Convert BGR → RGB → PIL Image.
        3. Save as optimised animated GIF with Pillow.

    Returns True on success, False if Pillow is unavailable or frames is empty.
    """
    if not PIL_AVAILABLE or not frames:
        return False

    pil_frames = []
    for bgr in frames:
        h, w = bgr.shape[:2]
        if w > GIF_MAX_WIDTH:
            scale   = GIF_MAX_WIDTH / w
            new_w   = GIF_MAX_WIDTH
            new_h   = int(h * scale)
            bgr     = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_frames.append(PilImage.fromarray(rgb))

    duration_ms = int(1000 / GIF_FPS)   # milliseconds per frame
    pil_frames[0].save(
        gif_path,
        format       = "GIF",
        save_all     = True,
        append_images= pil_frames[1:],
        loop         = 0,               # loop forever
        duration     = duration_ms,
        optimize     = True,
    )
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  TELEGRAM ALERT  (non-blocking — runs in a daemon thread)
# ══════════════════════════════════════════════════════════════════════════════

_last_alert_time: float = 0.0
_active_threads: list  = []   # tracks in-flight upload threads
_telegram_lock          = threading.Lock()  # serialises API calls across threads


# Maximum number of 429-retry attempts before giving up on one upload
_MAX_RETRIES = 4


def _telegram_post_with_retry(method: str, base_url: str, **kwargs) -> "requests.Response | None":
    """
    POST to a Telegram API method, automatically honouring 429 retry_after values.

    method   : e.g. "sendMessage" or "sendAnimation"
    **kwargs : forwarded directly to requests.post (json=, data=, files=, timeout=)

    Returns the final Response, or None if all retries are exhausted.
    """
    url = f"{base_url}/{method}"
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            resp = requests.post(url, **kwargs)
        except requests.exceptions.RequestException as exc:
            print(f"  [Telegram] {method} network error (attempt {attempt}): {exc}")
            return None

        if resp.status_code == 200:
            return resp

        if resp.status_code == 429:
            # Telegram tells us exactly how long to wait — respect it
            try:
                retry_after = int(resp.json().get("parameters", {}).get("retry_after", 15))
            except Exception:
                retry_after = 15
            print(f"  [Telegram] 429 rate-limited — waiting {retry_after}s "
                  f"(attempt {attempt}/{_MAX_RETRIES})")
            time.sleep(retry_after)
            continue   # retry the same request

        # any other non-200 status: log and abort
        print(f"  [Telegram] {method} {resp.status_code}: {resp.text[:120]}")
        return resp

    print(f"  [Telegram] {method} gave up after {_MAX_RETRIES} retries.")
    return None


def _send_in_thread(message: str, gif_frames: list):
    """
    Runs in a background thread:
    1. Acquire the global Telegram lock so only one thread hits the API at a time.
    2. POST text alert via sendMessage (with retry).
    3. Build GIF from annotated frames.
    4. Upload GIF via sendAnimation (with retry).
    5. Delete temp file.
    """
    import os
    base_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

    # Serialise ALL Telegram calls through a single lock.
    # This prevents multiple background threads from firing concurrent uploads
    # which would each get 429-ed independently and waste retry time.
    with _telegram_lock:

        # ── step 1: text message ─────────────────────────────────────────────
        _telegram_post_with_retry(
            "sendMessage", base_url,
            json    = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"},
            timeout = 10,
        )

        # ── step 2: build GIF ────────────────────────────────────────────────
        if not PIL_AVAILABLE or not gif_frames:
            return

        gif_path = f"outputs/alert_{int(time.time())}.gif"
        try:
            ok = build_gif(gif_frames, gif_path)
            if not ok:
                return
        except Exception as exc:
            print(f"  [GIF] Build failed: {exc}")
            return

        # ── step 3: send GIF as animation (auto-plays inline in Telegram) ────
        try:
            with open(gif_path, "rb") as f:
                resp = _telegram_post_with_retry(
                    "sendAnimation", base_url,
                    data    = {"chat_id": TELEGRAM_CHAT_ID,
                               "caption": "🎞 Evidence clip (last ~5s before alert)"},
                    files   = {"animation": (gif_path, f, "image/gif")},
                    timeout = 45,
                )
            if resp is not None and resp.status_code == 200:
                print(f"  [Telegram] GIF sent (auto-play): {gif_path}")
        finally:
            try:
                os.remove(gif_path)
            except OSError:
                pass


def send_telegram_alert(message: str, gif_frames: list) -> bool:
    """
    Fire a text + GIF alert respecting the cooldown window.
    The cooldown check runs on the main thread (fast), the actual network
    work runs in a background thread (slow, retried).
    Returns True if dispatched, False if suppressed by cooldown.
    """
    global _last_alert_time
    now = time.time()
    if now - _last_alert_time < ALERT_COOLDOWN_SEC:
        return False
    _last_alert_time = now
    frames_copy = list(gif_frames)   # snapshot before deque mutates
    t = threading.Thread(
        target = _send_in_thread,
        args   = (message, frames_copy),
        daemon = True,
    )
    _active_threads.append(t)   # register before start so join() never misses it
    t.start()
    return True


def telegram_configured() -> bool:
    return (
        TELEGRAM_BOT_TOKEN not in ("", "YOUR_BOT_TOKEN_HERE")
        and TELEGRAM_CHAT_ID not in ("", "YOUR_CHAT_ID_HERE")
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SKELETON EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_top2_persons(yolo_result) -> np.ndarray:
    """
    Parse one YOLO-Pose result and return shape (2, 17, 3) — [x, y, conf].

    Selection: if >2 detections, keep the 2 with the largest bounding-box area
               (closest to camera / most prominent in frame).
    Padding:   missing persons are filled with zeros.
    """
    frame_data = np.zeros((2, 17, 3), dtype=np.float32)

    if yolo_result.keypoints is None or yolo_result.boxes is None:
        return frame_data

    kps   = yolo_result.keypoints.data.cpu().numpy()   # (N, 17, 3)
    boxes = yolo_result.boxes.xyxy.cpu().numpy()        # (N, 4)
    n     = len(kps)

    if n == 0:
        return frame_data

    if n <= 2:
        idx = list(range(n))
    else:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        idx   = np.argsort(areas)[::-1][:2].tolist()

    for slot, pi in enumerate(idx):
        frame_data[slot] = kps[pi]   # (17, 3)

    return frame_data                # (2, 17, 3)


# ══════════════════════════════════════════════════════════════════════════════
#  TENSOR BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_tensor(window: deque, device: torch.device) -> torch.Tensor:
    """
    Convert a full deque of 30 × (2, 17, 3) frames into a model-ready tensor.

    Pipeline
    --------
    list of 30 × (2,17,3)
      → np.stack  → (30, 2, 17, 3)   [T, M, V, C]
      → transpose → (3, 30, 17, 2)   [C, T, V, M]
      → expand    → (1, 3, 30, 17, 2) [N, C, T, V, M]
      → torch tensor  float32  on device
    """
    arr = np.stack(list(window), axis=0)          # (T, M, V, C)
    arr = arr.transpose(3, 0, 2, 1)               # (C, T, V, M)
    arr = np.expand_dims(arr, axis=0)             # (1, C, T, V, M)
    return torch.from_numpy(arr.astype(np.float32)).to(device)


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_stgcn(checkpoint_path: str, device: torch.device) -> DrishtiSTGCN:
    if not Path(checkpoint_path).exists():
        print(f"[FATAL] Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    ckpt  = torch.load(checkpoint_path, map_location=device)
    cfg   = ckpt.get("cfg", {})

    graph = CocoGraph(cfg.get("num_joints", 17))
    model = DrishtiSTGCN(
        graph          = graph,
        in_channels    = cfg.get("in_channels",   3),
        base_channels  = cfg.get("base_channels", 64),
        num_classes    = cfg.get("num_classes",   2),
        num_persons    = cfg.get("num_persons",   2),
        dropout        = 0.0,   # always disable dropout at inference
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # move adjacency buffers to device
    for module in model.modules():
        if hasattr(module, "A"):
            module.A = module.A.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  ST-GCN loaded  ({n_params:,} params)  from: {checkpoint_path}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  OVERLAY DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def draw_status_banner(frame: np.ndarray, label: int, prob: float,
                       smoothed_prob: float, streak: int, fps: float) -> np.ndarray:
    """
    Draw a semi-transparent status banner at the top of the frame.
    Shows: class label, raw probability, smoothed probability, alert streak, FPS.
    """
    h, w = frame.shape[:2]
    banner_h = 70

    # semi-transparent background
    overlay = frame.copy()
    color_bg = (0, 0, 180) if label == 1 else (0, 120, 0)
    cv2.rectangle(overlay, (0, 0), (w, banner_h), color_bg, -1)
    cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0, frame)

    # main label
    label_text  = "!! VIOLENCE DETECTED !!" if label == 1 else "NORMAL"
    text_color  = (0, 0, 255) if label == 1 else (0, 255, 100)
    cv2.putText(frame, label_text, (12, 48),
                FONT, 1.4, text_color, 3, cv2.LINE_AA)

    # probability pill (top-right)
    prob_text = f"P={smoothed_prob:.2f}  raw={prob:.2f}"
    cv2.putText(frame, prob_text, (w - 340, 30),
                FONT, 0.65, (220, 220, 220), 1, cv2.LINE_AA)

    # streak + FPS (second line)
    detail = f"streak={streak}  FPS={fps:.1f}"
    cv2.putText(frame, detail, (w - 230, 60),
                FONT, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    return frame


def draw_buffer_bar(frame: np.ndarray, filled: int, total: int = 30) -> np.ndarray:
    """Progress bar showing how full the rolling window is before first inference."""
    if filled >= total:
        return frame
    h, w = frame.shape[:2]
    bar_w = int(w * filled / total)
    cv2.rectangle(frame, (0, h - 8), (w, h), (40, 40, 40), -1)
    cv2.rectangle(frame, (0, h - 8), (bar_w, h), (0, 200, 255), -1)
    msg = f"Buffering {filled}/{total} frames..."
    cv2.putText(frame, msg, (10, h - 12),
                FONT, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def draw_prob_history(frame: np.ndarray,
                      history: list,
                      panel_w: int = 200,
                      panel_h: int = 80) -> np.ndarray:
    """Mini sparkline of violence probability in the bottom-left corner."""
    if len(history) < 2:
        return frame
    fh, fw = frame.shape[:2]
    x0, y0 = 10, fh - panel_h - 20

    # background
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  (20, 20, 20), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  (80, 80, 80), 1)

    # 0.5 threshold line
    mid_y = y0 + panel_h // 2
    cv2.line(frame, (x0, mid_y), (x0 + panel_w, mid_y), (80, 80, 80), 1)

    # plot line
    n = len(history)
    pts = []
    for i, p in enumerate(history):
        px = x0 + int(i * panel_w / max(n - 1, 1))
        py = y0 + panel_h - int(p * panel_h)
        pts.append((px, py))

    for i in range(len(pts) - 1):
        col = (0, 80, 255) if history[i] > 0.5 else (0, 200, 80)
        cv2.line(frame, pts[i], pts[i + 1], col, 2, cv2.LINE_AA)

    cv2.putText(frame, "P(violence)", (x0 + 4, y0 + 12),
                FONT, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
    return frame


# ══════════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Drishti — real-time violence detection demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python drishti_demo.py --video cctv_clip.mp4
  python drishti_demo.py --webcam 0
  python drishti_demo.py --video clip.mp4 --save output.avi --no-display
  python drishti_demo.py --video clip.mp4 --threshold 0.65 --cooldown 10
        """,
    )
    src = p.add_mutually_exclusive_group(required=False)
    src.add_argument("--video",       default=VIDEO_PATH,  help="Path to input video file")
    src.add_argument("--webcam",      type=int, default=None,
                     help="Webcam index (0 = default cam)")

    p.add_argument("--checkpoint",    default=MODEL_CHECKPOINT)
    p.add_argument("--yolo",          default=YOLO_MODEL_PATH)
    p.add_argument("--threshold",     type=float, default=VIOLENCE_THRESHOLD,
                   help="Softmax probability threshold to call violence")
    p.add_argument("--cooldown",      type=int,   default=ALERT_COOLDOWN_SEC,
                   help="Seconds between Telegram alerts")
    p.add_argument("--stride",        type=int,   default=STRIDE,
                   help="Run ST-GCN every N frames (1 = every frame)")
    p.add_argument("--save",          default=None,
                   help="Path to save annotated output video (e.g. output.avi)")
    p.add_argument("--no-display",    action="store_true",
                   help="Run headless (no cv2.imshow); useful for servers")
    p.add_argument("--no-telegram",   action="store_true",
                   help="Disable Telegram alerts even if token is configured")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    # ── apply CLI overrides to globals ────────────────────────────────────────
    global ALERT_COOLDOWN_SEC, VIOLENCE_THRESHOLD, STRIDE
    ALERT_COOLDOWN_SEC = args.cooldown
    VIOLENCE_THRESHOLD = args.threshold
    STRIDE             = args.stride

    # ── device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu  = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory // (1024**2)
        print(f"\n  Device  : {gpu}  ({vram} MB VRAM)")
    else:
        print("\n  Device  : CPU")

    # ── models ────────────────────────────────────────────────────────────────
    print(f"\n  Loading YOLO  : {args.yolo}")
    yolo_model = YOLO(args.yolo)

    print(f"  Loading ST-GCN: {args.checkpoint}")
    stgcn = load_stgcn(args.checkpoint, device)

    # ── video source ──────────────────────────────────────────────────────────
    source = args.webcam if args.webcam is not None else args.video
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[FATAL] Cannot open source: {source}")
        sys.exit(1)

    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_type = f"webcam:{source}" if args.webcam is not None else str(args.video)
    print(f"  Source  : {src_type}  ({src_w}×{src_h} @ {src_fps:.1f} fps)")

    # ── optional video writer ─────────────────────────────────────────────────
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(args.save, fourcc, src_fps, (src_w, src_h))
        print(f"  Saving  : {args.save}")

    # ── Telegram check ────────────────────────────────────────────────────────
    alerts_enabled = telegram_configured() and not args.no_telegram
    if alerts_enabled:
        print(f"  Telegram: ENABLED  (cooldown={ALERT_COOLDOWN_SEC}s)")
    else:
        print("  Telegram: DISABLED  (set BOT_TOKEN + CHAT_ID to enable)")

    print(f"\n  Press 'q' to quit\n{'─'*50}")

    # ── state ─────────────────────────────────────────────────────────────────
    window          = deque(maxlen=WINDOW_SIZE)
    pred_smooth     = deque(maxlen=SMOOTH_WINDOW)   # rolling violence probs
    prob_history    = deque(maxlen=120)             # sparkline data (last 120 preds)
    # GIF evidence buffer: always holds the last GIF_FRAMES annotated BGR frames.
    # When an alert fires we snapshot this deque into the background thread.
    gif_buffer      = deque(maxlen=GIF_FRAMES)

    current_label   = 0
    current_prob    = 0.0
    smoothed_prob   = 0.0
    violence_streak = 0
    frames_since_inference = 0

    # FPS tracking
    fps_deque     = deque(maxlen=30)
    t_prev        = time.perf_counter()

    frame_count   = 0
    alert_count   = 0

    # ── main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("  End of stream.")
            break

        frame_count += 1

        # ── YOLO inference ────────────────────────────────────────────────────
        results      = yolo_model.predict(
            frame,
            conf    = CONF_THRESHOLD,
            verbose = False,
            stream  = False,
        )
        result       = results[0]
        anno_frame   = result.plot()                   # skeleton drawn by YOLO

        skeleton     = extract_top2_persons(result)    # (2, 17, 3)
        window.append(skeleton)

        # keep a rolling buffer of annotated frames for the GIF evidence clip
        gif_buffer.append(anno_frame.copy())

        # ── ST-GCN inference (every STRIDE frames once buffer is full) ────────
        frames_since_inference += 1
        if len(window) == WINDOW_SIZE and frames_since_inference >= STRIDE:
            frames_since_inference = 0

            with torch.no_grad():
                tensor = build_tensor(window, device)      # (1, 3, 30, 17, 2)
                logits = stgcn(tensor)                     # (1, 2)
                probs  = F.softmax(logits, dim=1)
                violence_prob  = float(probs[0, 1].item())
                current_prob   = violence_prob
                current_label  = 1 if violence_prob >= VIOLENCE_THRESHOLD else 0

            # ── smoothing ────────────────────────────────────────────────────
            pred_smooth.append(violence_prob)
            smoothed_prob = float(np.mean(pred_smooth))
            prob_history.append(smoothed_prob)

            # ── streak counter ────────────────────────────────────────────────
            if smoothed_prob >= VIOLENCE_THRESHOLD:
                violence_streak += 1
            else:
                violence_streak = 0

            # ── Telegram alert ────────────────────────────────────────────────
            if violence_streak >= VIOLENCE_STREAK and alerts_enabled:
                ts  = time.strftime("%Y-%m-%d %H:%M:%S")
                msg = (
                    f"🚨 *DRISHTI ALERT*\n"
                    f"Violence detected at `{ts}`\n"
                    f"Confidence: *{smoothed_prob*100:.1f}%*\n"
                    f"Source: `{src_type}`"
                )
                if send_telegram_alert(msg, gif_buffer):
                    alert_count += 1
                    gif_status = "+ GIF" if PIL_AVAILABLE else "(no GIF — pip install Pillow)"
                    print(f"  [ALERT #{alert_count}] Telegram sent {gif_status}  "
                          f"P={smoothed_prob:.3f}  streak={violence_streak}")

        # ── draw overlay ──────────────────────────────────────────────────────
        t_now = time.perf_counter()
        fps_deque.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        fps    = float(np.mean(fps_deque))

        draw_status_banner(anno_frame, current_label, current_prob,
                           smoothed_prob, violence_streak, fps)
        draw_buffer_bar(anno_frame, len(window), WINDOW_SIZE)
        draw_prob_history(anno_frame, list(prob_history))

        # ── display ───────────────────────────────────────────────────────────
        if not args.no_display:
            cv2.imshow("Drishti — Violence Detection", anno_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("  'q' pressed — quitting.")
                break
            # 's' → save a snapshot
            if key == ord("s"):
                snap = f"outputs/snapshot_{int(time.time())}.jpg"
                cv2.imwrite(snap, anno_frame)
                print(f"  Snapshot saved: {snap}")

        # ── write to file ─────────────────────────────────────────────────────
        if writer:
            writer.write(anno_frame)

    # ── cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Block until every background GIF upload finishes.
    # Without this, Python kills daemon threads the instant the main script
    # exits — your GIF would be 80% uploaded and then silently dropped.
    pending = [t for t in _active_threads if t.is_alive()]
    if pending:
        print(f"  [Network] Waiting for {len(pending)} background upload(s) to finish...")
        for t in pending:
            t.join()
        print("  [Network] All uploads complete.")

    print(f"\n{'═'*50}")
    print(f"  DRISHTI — Session Summary")
    print(f"{'═'*50}")
    print(f"  Frames processed : {frame_count}")
    print(f"  Telegram alerts  : {alert_count}")
    print(f"  Final label      : {'VIOLENCE' if current_label else 'NORMAL'}")
    print(f"  Final P(violence): {smoothed_prob:.4f}")
    print(f"{'═'*50}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()