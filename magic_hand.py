"""
Doctor Strange - Sling Ring Portal Effect
==========================================
Matches the exact portal aesthetic: rune outer ring, geometric star layers,
inner mandala web, orange-red glow, ember sparks.

Gestures:
  Open Hand  → Full portal appears on palm
  Fist       → Portal collapses / explodes
  Point      → Portal follows fingertip + shoots beam
  Peace ✌   → Dual mini portals on each fingertip

Controls: ESC = Quit | S = Screenshot
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import random
import time
import os

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# ── Color palette (BGR) matching reference ────────────────────────────────────
C_OUTER_RING  = (0,  60, 200)    # deep red outer ring
C_RUNE_TEXT   = (0,  80, 220)    # rune glyph red
C_MID_RING    = (0, 120, 240)    # mid orange-red
C_STAR        = (0, 160, 255)    # bright orange star lines
C_INNER_WEB   = (0, 200, 255)    # gold inner web
C_CORE        = (20, 220, 255)   # bright gold core
C_GLOW        = (0,  40, 180)    # dark red glow fill
C_EMBER       = (0, 140, 255)    # ember spark orange
C_EMBER2      = (0,  80, 200)    # dim ember red

# ── Particle / Ember ──────────────────────────────────────────────────────────
class Ember:
    def __init__(self, x, y):
        a = random.uniform(0, 2 * math.pi)
        speed = random.uniform(0.3, 2.5)
        self.x = float(x) + random.uniform(-60, 60)
        self.y = float(y) + random.uniform(-60, 60)
        self.vx = math.cos(a) * speed
        self.vy = math.sin(a) * speed - random.uniform(0.5, 2.0)  # drift upward
        self.life = random.uniform(0.5, 1.8)
        self.max_life = self.life
        self.size = random.randint(1, 3)
        self.color = random.choice([C_EMBER, C_EMBER2, C_STAR])

    def update(self, dt):
        self.x += self.vx
        self.y += self.vy
        self.vy -= 0.02  # slight upward drift
        self.vx *= 0.99
        self.life -= dt
        return self.life > 0

    def draw(self, canvas):
        alpha = max(0.0, self.life / self.max_life)
        c = tuple(int(ch * alpha) for ch in self.color)
        x, y = int(self.x), int(self.y)
        if 0 <= x < canvas.shape[1] and 0 <= y < canvas.shape[0]:
            cv2.circle(canvas, (x, y), self.size, c, -1)


# ── Draw helpers ──────────────────────────────────────────────────────────────

SHIELD_IMAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Screenshot 2026-04-15 181243.png')
SHIELD_IMAGE = cv2.imread(SHIELD_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
if SHIELD_IMAGE is None:
    print(f"Failed to load user image: {SHIELD_IMAGE_PATH}")

def draw_portal(canvas, cx, cy, base_r, angle, scale=1.0):
    r = int(base_r * scale)
    if r < 10 or SHIELD_IMAGE is None:
        return

    # Expand the radius slightly for visual effect matching original logic
    # The shield fits inside target_size
    target_size = 2 * r

    # Resize image
    hw_ratio = SHIELD_IMAGE.shape[0] / SHIELD_IMAGE.shape[1]
    resized_w = target_size
    resized_h = int(target_size * hw_ratio)
    
    resized = cv2.resize(SHIELD_IMAGE, (resized_w, resized_h), interpolation=cv2.INTER_AREA)

    # Put it in a square canvas for rotation to prevent clipping
    max_dim = max(resized_w, resized_h)
    padded = np.zeros((max_dim, max_dim, SHIELD_IMAGE.shape[2]), dtype=np.uint8)
    y_off = (max_dim - resized_h) // 2
    x_off = (max_dim - resized_w) // 2
    padded[y_off:y_off+resized_h, x_off:x_off+resized_w] = resized

    # Rotate
    center = (max_dim // 2, max_dim // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(padded, M, (max_dim, max_dim), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

    ch, cw = canvas.shape[:2]

    x1 = int(cx - max_dim // 2)
    y1 = int(cy - max_dim // 2)
    x2 = x1 + max_dim
    y2 = y1 + max_dim

    ix1, iy1 = 0, 0
    ix2, iy2 = max_dim, max_dim

    # Bounds clipping
    if x1 < 0:
        ix1 -= x1
        x1 = 0
    if y1 < 0:
        iy1 -= y1
        y1 = 0
    if x2 > cw:
        ix2 -= (x2 - cw)
        x2 = cw
    if y2 > ch:
        iy2 -= (y2 - ch)
        y2 = ch

    if x1 >= x2 or y1 >= y2:
        return

    patch = rotated[iy1:iy2, ix1:ix2]
    bg_patch = canvas[y1:y2, x1:x2]

    # Blend
    if patch.shape[2] == 4:
        alpha = patch[:, :, 3:] / 255.0
        rgb = patch[:, :, :3]
        blended = (rgb * alpha) + bg_patch
        canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        blended = cv2.add(bg_patch, patch[:,:,:3])
        canvas[y1:y2, x1:x2] = blended


# ── Gesture detection ─────────────────────────────────────────────────────────
def lm_px(lms, idx, w, h):
    return int(lms.landmark[idx].x * w), int(lms.landmark[idx].y * h)

def get_finger_states(lms, w, h):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    ext = []
    tx, _ = lm_px(lms, 4, w, h)
    tx2, _ = lm_px(lms, 3, w, h)
    ext.append(tx < tx2)
    for tip, pip in zip(tips[1:], pips[1:]):
        ext.append(lm_px(lms, tip, w, h)[1] < lm_px(lms, pip, w, h)[1])
    return {
        "count": sum(ext), "extended": ext,
        "thumb": ext[0], "index": ext[1], "middle": ext[2], "ring": ext[3], "pinky": ext[4],
        "tip_index": lm_px(lms, 8, w, h),
        "tip_middle": lm_px(lms, 12, w, h),
        "palm": lm_px(lms, 9, w, h),
        "wrist": lm_px(lms, 0, w, h),
    }

def classify_gesture(fs):
    c = fs["count"]
    if c == 0: return "FIST"
    if c == 5: return "OPEN"
    if c == 1 and fs["index"]: return "POINT"
    if c == 2 and fs["index"] and fs["middle"]: return "PEACE"
    return "OPEN"


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    embers = []
    angle = 0.0
    portal_scale = 0.0      # animate in/out
    target_scale = 0.0
    portal_cx, portal_cy = 0, 0

    # For FIST explosion
    explode_timer = 0.0
    exploding = False

    prev_time = time.time()
    screenshot_dir = os.path.expanduser("~/Desktop")

    print("Doctor Strange Portal Running!")
    print("Open hand → Portal | Fist → Explode | Point → Beam | Peace → Twin portals")
    print("ESC = Quit | S = Screenshot")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        now = time.time()
        dt = min(now - prev_time, 0.05)
        prev_time = now
        angle += 2.5

        # Effect canvas (black, additive blend onto frame)
        fx = np.zeros((h, w, 3), dtype=np.uint8)

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        gesture = None
        fs = None

        if result.multi_hand_landmarks:
            lms = result.multi_hand_landmarks[0]

            # Subtle hand skeleton
            mp_draw.draw_landmarks(
                frame, lms, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 60, 150), thickness=1, circle_radius=2),
                mp_draw.DrawingSpec(color=(0, 40, 120), thickness=1),
            )

            fs = get_finger_states(lms, w, h)
            gesture = classify_gesture(fs)
            cx, cy = fs["palm"]

            # ── OPEN: full portal on palm ──────────────────────────────────
            if gesture == "OPEN":
                portal_cx, portal_cy = cx, cy
                target_scale = 1.0
                portal_scale += (target_scale - portal_scale) * 0.12
                exploding = False

                # Ember burst from ring edge
                base_r = 120 * portal_scale
                if random.random() < 0.7:
                    for _ in range(4):
                        a = random.uniform(0, 2 * math.pi)
                        ex = int(cx + base_r * math.cos(a))
                        ey = int(cy + base_r * math.sin(a))
                        embers.append(Ember(ex, ey))

                draw_portal(fx, cx, cy, 120, angle, scale=portal_scale)

            # ── FIST: collapse + explode ───────────────────────────────────
            elif gesture == "FIST":
                if not exploding:
                    exploding = True
                    explode_timer = 0.4
                    # Burst embers
                    for _ in range(60):
                        embers.append(Ember(portal_cx, portal_cy))

                target_scale = 0.0
                portal_scale += (target_scale - portal_scale) * 0.18

                if portal_scale > 0.05:
                    draw_portal(fx, portal_cx, portal_cy, 120, angle, scale=portal_scale)

                # Shockwave rings
                if explode_timer > 0:
                    explode_timer -= dt
                    shock_r = int(120 * (1 - explode_timer / 0.4) * 2.5)
                    alpha = explode_timer / 0.4
                    sc = tuple(int(ch * alpha) for ch in C_STAR)
                    cv2.circle(fx, (portal_cx, portal_cy), shock_r, sc, 2)
                    cv2.circle(fx, (portal_cx, portal_cy), int(shock_r * 0.6),
                               tuple(int(ch * alpha * 0.5) for ch in C_MID_RING), 1)

            # ── POINT: mini portal follows fingertip + beam ───────────────
            elif gesture == "POINT":
                tx, ty = fs["tip_index"]
                portal_cx, portal_cy = tx, ty
                target_scale = 0.5
                portal_scale += (target_scale - portal_scale) * 0.15

                draw_portal(fx, tx, ty, 80, angle * 1.5, scale=portal_scale)

                # Beam from fingertip outward
                dx = tx - cx
                dy = ty - cy
                ln = math.sqrt(dx*dx + dy*dy) or 1
                dx /= ln; dy /= ln
                for seg in range(0, 400, 30):
                    bx = int(tx + dx * seg + random.randint(-6, 6))
                    by = int(ty + dy * seg + random.randint(-6, 6))
                    bx2 = int(tx + dx * (seg + 30) + random.randint(-6, 6))
                    by2 = int(ty + dy * (seg + 30) + random.randint(-6, 6))
                    cv2.line(fx, (bx, by), (bx2, by2), C_STAR, 2)
                    cv2.line(fx, (bx, by), (bx2, by2), C_INNER_WEB, 1)

                # Embers along beam
                if random.random() < 0.5:
                    for _ in range(2):
                        bd = random.uniform(0, 300)
                        embers.append(Ember(int(tx + dx * bd), int(ty + dy * bd)))

            # ── PEACE: twin portals on each fingertip ─────────────────────
            elif gesture == "PEACE":
                target_scale = 0.6
                portal_scale += (target_scale - portal_scale) * 0.1

                it = fs["tip_index"]
                mt = fs["tip_middle"]
                draw_portal(fx, it[0], it[1], 70, angle * 1.2, scale=portal_scale)
                draw_portal(fx, mt[0], mt[1], 70, -angle * 1.2, scale=portal_scale)

                # Arc between them
                for seg in range(10):
                    t1 = seg / 10
                    t2 = (seg + 1) / 10
                    mx1 = int(it[0] + (mt[0] - it[0]) * t1)
                    my1 = int(it[1] + (mt[1] - it[1]) * t1 + math.sin(t1 * math.pi) * -30)
                    mx2 = int(it[0] + (mt[0] - it[0]) * t2)
                    my2 = int(it[1] + (mt[1] - it[1]) * t2 + math.sin(t2 * math.pi) * -30)
                    cv2.line(fx, (mx1, my1), (mx2, my2), C_INNER_WEB, 2)

                # Embers from both tips
                if random.random() < 0.6:
                    embers.append(Ember(it[0], it[1]))
                    embers.append(Ember(mt[0], mt[1]))

        else:
            # No hand → slowly close portal
            target_scale = 0.0
            portal_scale += (target_scale - portal_scale) * 0.08
            if portal_scale > 0.05:
                draw_portal(fx, portal_cx, portal_cy, 120, angle, scale=portal_scale)

        # ── Update and draw embers ─────────────────────────────────────────
        embers = [e for e in embers if e.update(dt)]
        for e in embers:
            e.draw(fx)

        # ── Additive blend fx onto frame ──────────────────────────────────
        frame = cv2.add(frame, fx)

        # ── HUD ───────────────────────────────────────────────────────────
        label = gesture if gesture else "No Hand"
        color_map = {"OPEN": C_STAR, "FIST": C_OUTER_RING, "POINT": C_INNER_WEB, "PEACE": C_CORE}
        hud_col = color_map.get(label, (150, 150, 150))
        cv2.putText(frame, f"Gesture: {label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, hud_col, 2)
        cv2.putText(frame, "ESC=Quit | S=Screenshot", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)

        cv2.imshow("Doctor Strange Portal", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key in (ord('s'), ord('S')):
            fname = os.path.join(screenshot_dir, f"strange_{int(time.time())}.jpg")
            cv2.imwrite(fname, frame)
            print(f"Saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
