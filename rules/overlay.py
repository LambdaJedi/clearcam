"""Draw tracked objects, with flagged ones in red (BGR frames, as OpenCV uses)."""
import cv2

RED = (0, 0, 255)
OK = (80, 200, 80)
WHITE = (255, 255, 255)


def draw_flagged(frame, tracks, flags, labels=None):
    """Return frame with every track boxed: green if fine, thick red + reason label if flagged.

    tracks: iterable of (track_id, class_id, x1, y1, x2, y2, score)
    flags:  iterable of rules.engine.Flag
    labels: optional class-id -> name list (e.g. COCO names)
    """
    reasons: dict[int, list[str]] = {}
    for f in flags:
        reasons.setdefault(int(f.track_id), []).append(f.reason)
    h, w = frame.shape[:2]
    for t in tracks:
        tid, cid = int(t[0]), int(t[1])
        x1, y1, x2, y2 = (int(max(0, min(v, lim))) for v, lim in zip(t[2:6], (w - 1, h - 1, w - 1, h - 1)))
        name = labels[cid] if labels and 0 <= cid < len(labels) else str(cid)
        if tid in reasons:
            cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 4)
            text = f"SUSPICIOUS {name}: " + "; ".join(reasons[tid])
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = max(0, y1 - th - 8)
            left = max(0, min(x1, w - 1 - (tw + 4)))  # slide left so the whole label stays inside the frame
            cv2.rectangle(frame, (left, top), (min(w - 1, left + tw + 4), top + th + 8), RED, -1)
            cv2.putText(frame, text, (left + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), OK, 2)
    return frame