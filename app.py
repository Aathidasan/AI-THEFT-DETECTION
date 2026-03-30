"""
=============================================================
  AI THEFT / CONCEALMENT DETECTION  –  Grocery Store
  Built on YOLOv8-Pose + YOLOv8 object detection
  Alerts via Telegram bot with annotated snapshot
=============================================================

HOW IT WORKS
------------
1. YOLOv8-Pose tracks every person's skeleton (wrist & hip keypoints).
2. YOLOv8n detects shelf products (anything that is NOT a person).
3. A state-machine per tracked person watches for:
       IDLE → HOLDING (item near wrist) → CONCEALED (item disappears
       inside pocket/body zone) → ALERT sent to Telegram
4. A 2-minute cooldown per person prevents alert spam.

REQUIREMENTS
------------
    pip install ultralytics opencv-python requests

MODELS (auto-downloaded on first run)
------
    yolov8n-pose.pt   ← pose estimation (skeleton)
    yolov8n.pt        ← object detection  (products)
"""

from ultralytics import YOLO
import cv2
import requests
import time
import numpy as np

# ─────────────────────────────────────────────
#  TELEGRAM CONFIG  –  fill in your credentials
# ─────────────────────────────────────────────
BOT_TOKEN = "8776337342:AAFuFVhYClzL_dX7NjIym6FJFhRpgoj4ct0"   # e.g. "7123456789:AAFxxxx"
CHAT_ID   = "8439907366"     # e.g. "-100123456789"

# ─────────────────────────────────────────────
#  DETECTION THRESHOLDS (tune to your camera)
# ─────────────────────────────────────────────
PERSON_CONF        = 0.55   # min confidence to count as a person
OBJECT_CONF        = 0.45   # min confidence to count as a product
WRIST_PROXIMITY_PX = 120    # pixels — item must be this close to wrist → "holding"
POCKET_ZONE_RATIO  = 0.55   # fraction down the person bbox = start of pocket zone
CONCEAL_FRAMES     = 12     # item must be missing for this many frames → "concealed"
ALERT_COOLDOWN_S   = 120    # seconds between alerts per-track-id

# Product class IDs in COCO (the classes yolov8n is trained on).
# Expand this list with IDs relevant to your store.
# Full list: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml
PRODUCT_CLASS_IDS = {
    39,  # bottle
    40,  # wine glass
    41,  # cup
    42,  # fork
    43,  # knife
    44,  # spoon
    45,  # bowl
    46,  # banana
    47,  # apple
    48,  # sandwich
    49,  # orange
    50,  # broccoli
    51,  # carrot
    52,  # hot dog
    53,  # pizza
    54,  # donut
    55,  # cake
    67,  # cell phone  (people sometimes pocket these)
    73,  # book
    76,  # scissors
    79,  # toothbrush
    84,  # book (alt)
}


# ─────────────────────────────────────────────
#  TELEGRAM HELPERS
# ─────────────────────────────────────────────

def send_telegram_message(text: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=10)


def send_telegram_photo(photo_path: str, caption: str) -> None:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(photo_path, "rb") as photo:
        requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": caption},
            files={"photo": photo},
            timeout=15,
        )


# ─────────────────────────────────────────────
#  GEOMETRY HELPERS
# ─────────────────────────────────────────────

def box_center(box):
    """Return (cx, cy) of a bounding box [x1,y1,x2,y2]."""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def distance(p1, p2):
    return np.hypot(p1[0] - p2[0], p1[1] - p2[1])


def point_inside_box(point, box):
    """True if (px,py) is inside [x1,y1,x2,y2]."""
    px, py = point
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def pocket_zone(person_box):
    """
    Returns the lower portion of the person bounding box that
    corresponds to pockets / waist area.
    """
    x1, y1, x2, y2 = person_box
    h = y2 - y1
    pocket_top = y1 + h * POCKET_ZONE_RATIO
    return (x1, pocket_top, x2, y2)


# ─────────────────────────────────────────────
#  PER-PERSON STATE MACHINE
# ─────────────────────────────────────────────

class PersonState:
    """Tracks the concealment state for one tracked person."""

    IDLE      = "IDLE"
    HOLDING   = "HOLDING"
    CONCEALED = "CONCEALED"

    def __init__(self, track_id: int):
        self.track_id        = track_id
        self.state           = self.IDLE
        self.held_item_cls   = None   # name of the item being held
        self.missing_frames  = 0      # how many frames the item has been absent
        self.last_alert_time = 0.0

    def update(self, person_box, wrist_points, product_boxes_nearby):
        """
        person_box          : [x1,y1,x2,y2]
        wrist_points        : list of (x,y) for left/right wrists (may be empty)
        product_boxes_nearby: list of (cls_name, [x1,y1,x2,y2]) within frame
        Returns True if a concealment event should trigger an alert.
        """
        pzone = pocket_zone(person_box)

        # --- Find any product close to a wrist ---
        item_near_wrist = None
        for cls_name, pbox in product_boxes_nearby:
            item_cx, item_cy = box_center(pbox)
            for wx, wy in wrist_points:
                if distance((item_cx, item_cy), (wx, wy)) < WRIST_PROXIMITY_PX:
                    item_near_wrist = cls_name
                    break
            if item_near_wrist:
                break

        # --- Find any product inside the pocket zone ---
        item_in_pocket = None
        for cls_name, pbox in product_boxes_nearby:
            item_cx, item_cy = box_center(pbox)
            if point_inside_box((item_cx, item_cy), pzone):
                item_in_pocket = cls_name
                break

        # ── State transitions ──────────────────────────
        if self.state == self.IDLE:
            if item_near_wrist:
                self.state          = self.HOLDING
                self.held_item_cls  = item_near_wrist
                self.missing_frames = 0

        elif self.state == self.HOLDING:
            if item_near_wrist:
                # Still visibly holding — reset missing counter
                self.missing_frames = 0
            elif item_in_pocket:
                # Item moved into pocket zone
                self.state          = self.CONCEALED
                self.missing_frames = 0
            else:
                # Item not visible near wrist anymore
                self.missing_frames += 1
                if self.missing_frames >= CONCEAL_FRAMES:
                    # Item vanished while person is still here → concealment
                    self.state = self.CONCEALED

        elif self.state == self.CONCEALED:
            now = time.time()
            if now - self.last_alert_time > ALERT_COOLDOWN_S:
                self.last_alert_time = now
                self.state           = self.IDLE   # reset after alerting
                self.missing_frames  = 0
                return True           # ← TRIGGER ALERT

        return False


# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────

def main():
    pose_model   = YOLO("yolov8n-pose.pt")   # skeleton / person tracking
    object_model = YOLO("yolov8n.pt")         # product detection

    cap = cv2.VideoCapture(0)   # change to video path or RTSP URL if needed
    if not cap.isOpened():
        raise RuntimeError("Could not open camera / video source.")

    person_states: dict[int, PersonState] = {}   # track_id → PersonState
    snapshot_path = "theft_snapshot.jpg"

    print("[INFO] Starting theft detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # ── 1. Detect & track persons with pose ───────────────────
        pose_results = pose_model.track(
            frame,
            persist=True,
            classes=[0],          # 0 = person only
            conf=PERSON_CONF,
            verbose=False,
        )

        # ── 2. Detect products ─────────────────────────────────────
        obj_results = object_model(frame, conf=OBJECT_CONF, verbose=False)

        # Collect all detected product boxes (outside any person)
        product_boxes = []
        for r in obj_results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if cls_id in PRODUCT_CLASS_IDS:
                    coords   = list(map(int, box.xyxy[0]))
                    cls_name = object_model.names[cls_id]
                    product_boxes.append((cls_name, coords))
                    # Draw product box in blue
                    cv2.rectangle(display, (coords[0], coords[1]),
                                  (coords[2], coords[3]), (255, 150, 0), 2)
                    cv2.putText(display, cls_name,
                                (coords[0], coords[1] - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 150, 0), 1)

        # ── 3. Process each tracked person ────────────────────────
        alert_triggered = False
        alert_person_box = None

        for r in pose_results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            boxes     = r.boxes
            keypoints = r.keypoints   # shape: (N, 17, 3)

            for i, box in enumerate(boxes):
                track_id = int(box.id[0]) if box.id is not None else -1
                conf     = float(box.conf[0])
                pbox     = list(map(int, box.xyxy[0]))

                if track_id not in person_states:
                    person_states[track_id] = PersonState(track_id)

                # Extract wrist keypoints (indices 9=left, 10=right in COCO)
                wrists = []
                if keypoints is not None and i < len(keypoints.xy):
                    kps = keypoints.xy[i]   # shape (17, 2)
                    for idx in [9, 10]:
                        wx, wy = float(kps[idx][0]), float(kps[idx][1])
                        if wx > 0 and wy > 0:
                            wrists.append((wx, wy))

                # Only pass products that are inside or near the person's bounding box
                nearby_products = []
                px1, py1, px2, py2 = pbox
                margin = 80   # pixels of extra margin around person
                for cls_name, coords in product_boxes:
                    cx, cy = box_center(coords)
                    if (px1 - margin <= cx <= px2 + margin and
                            py1 - margin <= cy <= py2 + margin):
                        nearby_products.append((cls_name, coords))

                # Run state machine
                should_alert = person_states[track_id].update(
                    pbox, wrists, nearby_products
                )

                # Determine display color based on state
                state  = person_states[track_id].state
                pstate = person_states[track_id]
                color  = (0, 255, 0)   # green = idle
                if pstate.state == PersonState.HOLDING:
                    color = (0, 165, 255)   # orange = holding
                elif pstate.state == PersonState.CONCEALED:
                    color = (0, 0, 255)     # red = concealed

                # Draw person box + state label
                cv2.rectangle(display, (px1, py1), (px2, py2), color, 3)
                cv2.putText(display,
                            f"ID:{track_id} | {state}",
                            (px1, py1 - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Draw wrist dots
                for wx, wy in wrists:
                    cv2.circle(display, (int(wx), int(wy)), 6, (0, 255, 255), -1)

                # Draw pocket zone outline when holding/concealed
                if state in (PersonState.HOLDING, PersonState.CONCEALED):
                    pz = pocket_zone(pbox)
                    cv2.rectangle(display,
                                  (int(pz[0]), int(pz[1])),
                                  (int(pz[2]), int(pz[3])),
                                  (0, 0, 255), 1)

                if should_alert:
                    alert_triggered  = True
                    alert_person_box = pbox

        # ── 4. Send Telegram alert ─────────────────────────────────
        if alert_triggered:
            # Annotate snapshot with big red warning
            snap = display.copy()
            cv2.putText(snap, "⚠ THEFT DETECTED",
                        (20, 50), cv2.FONT_HERSHEY_DUPLEX,
                        1.2, (0, 0, 255), 3)

            # Crop the suspect for the alert photo (full frame + close-up)
            cv2.imwrite(snapshot_path, snap)

            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            msg = (
                "🚨 *THEFT ALERT* 🚨\n"
                f"Time: {timestamp}\n"
                "Behaviour: Item picked up and concealed in pocket/body area.\n"
                "Action required: Check camera feed immediately."
            )
            print(f"[ALERT] {msg}")
            try:
                send_telegram_message(msg)
                send_telegram_photo(snapshot_path, "📸 Suspect snapshot")
            except Exception as e:
                print(f"[WARNING] Telegram send failed: {e}")

        # ── 5. Display ─────────────────────────────────────────────
        cv2.putText(display,
                    "AI Theft Detection | 'q' to quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow("AI Theft Detection", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped.")


if __name__ == "__main__":
    main()