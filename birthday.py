# -*- coding: utf-8 -*-
import cv2
import mediapipe as mp
import numpy as np
import random
import math
import time
import pygame

# ======================================================================================
# --- CONFIGURATION & SETUP ---
# ======================================================================================

# --- Main Settings ---
CAM_WIDTH, CAM_HEIGHT = 1280, 720
WINDOW_NAME = "Professional Birthday Studio"
ASSETS_PATH = "assets/"

# --- Interaction Parameters ---
CLICK_COOLDOWN = 0.5 # Increased cooldown for stability
BLOW_MAR_MIN = 0.35
BLOW_MAR_MAX = 0.7
BLOW_RADIUS = 150

# --- AR Elements Configuration ---
CAKE_BASE_Y = CAM_HEIGHT - 60
CAKE_CENTER_X = int(CAM_WIDTH * 0.8) # Move cake to the right side
NUM_CANDLES = 5

# --- UI BUTTONS (Re-arranged as per request) ---
BUTTONS = {
    # Left Column
    "music":      {"text": "Music", "pos": (30, 50), "size": (160, 60), "is_on": False},
    "cake":       {"text": "Cake", "pos": (30, 130), "size": (160, 60), "is_on": False},
    "balloons":   {"text": "Balloon Pop", "pos": (30, 210), "size": (160, 60), "is_on": False},
    "props":      {"text": "Props", "pos": (30, 290), "size": (160, 60), "is_on": False},
    "photo":      {"text": "Take Photo", "pos": (30, 370), "size": (160, 60), "is_on": False},
    # Top Right Corner
    "background": {"text": "Bg", "pos": (CAM_WIDTH - 190, 50), "size": (160, 60), "is_on": False, "mode": 0},
}

# ======================================================================================
# --- INITIALIZATION & ASSET LOADING ---
# ======================================================================================

def initialize_libraries():
    """Initializes Pygame and all required MediaPipe models."""
    pygame.mixer.init()
    
    hands = mp.solutions.hands.Hands(min_detection_confidence=0.7, max_num_hands=1)
    face_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    selfie_segmentation = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    
    print("Libraries Initialized.")
    return hands, face_mesh, selfie_segmentation

def load_assets():
    """Loads all images and sounds into a dictionary."""
    assets = {}
    def load_img(key, path):
        try:
            img = cv2.imread(ASSETS_PATH + path, -1)
            if img is None: raise FileNotFoundError
            assets[key] = img
            print(f"Loaded: {path}")
        except FileNotFoundError:
            assets[key] = None # Set to None if not found
            print(f"ERROR: Not found - {path}")

    def load_sound(key, path):
        try:
            assets[key] = pygame.mixer.Sound(ASSETS_PATH + path)
            print(f"Loaded: {path}")
        except pygame.error:
            assets[key] = None
            print(f"ERROR: Not found - {path}")
    
    # Load images
    load_img('hat', 'hat.png')
    assets['backgrounds'] = []
    for i in range(1, 4):
        path = f"{ASSETS_PATH}background{i}.jpg"
        try:
            bg = cv2.imread(path)
            if bg is not None:
                assets['backgrounds'].append(cv2.resize(bg, (CAM_WIDTH, CAM_HEIGHT)))
                print(f"Loaded: {path}")
            else:
                print(f"ERROR: Failed to load or find image - {path}")
        except Exception as e:
            print(f"ERROR during loading {path}: {e}")

    # Load sounds
    try:
        pygame.mixer.music.load(ASSETS_PATH + 'happy_birthday.mp3')
        print("Loaded: happy_birthday.mp3")
    except pygame.error:
        print("ERROR: Not found - happy_birthday.mp3")
    load_sound('pop', 'pop.wav')

    return assets

# ======================================================================================
# --- HELPER & DRAWING FUNCTIONS ---
# ======================================================================================
def overlay_transparent(background, overlay, x, y):
    if overlay is None: return
    try:
        h, w, _ = overlay.shape
        bg_h, bg_w, _ = background.shape
        y1, y2 = max(0, y), min(bg_h, y + h)
        x1, x2 = max(0, x), min(bg_w, x + w)
        overlay_y1, overlay_y2 = max(0, -y), min(h, bg_h - y)
        overlay_x1, overlay_x2 = max(0, -x), min(w, bg_w - x)
        if y1 >= y2 or x1 >= x2 or overlay_y1 >= overlay_y2 or overlay_x1 >= overlay_x2: return
        
        alpha = overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2, 3] / 255.0
        inverse_alpha = 1.0 - alpha

        for c in range(0, 3):
            bg_slice = background[y1:y2, x1:x2, c]
            overlay_slice = overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2, c]
            background[y1:y2, x1:x2, c] = (alpha * overlay_slice + inverse_alpha * bg_slice)
    except Exception as e:
        pass # Silently fail

def get_landmark_pos(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)

def draw_buttons(frame, buttons):
    for btn in buttons.values():
        is_on = btn.get("is_on", False)
        mode = btn.get("mode", -1)
        btn_color = (0, 180, 0) if is_on or mode > 0 else (80, 80, 80)
        cv2.rectangle(frame, btn["pos"], (btn["pos"][0] + btn["size"][0], btn["pos"][1] + btn["size"][1]), btn_color, -1)
        cv2.putText(frame, btn["text"], (btn["pos"][0] + 20, btn["pos"][1] + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

def draw_cake_and_candles(frame, candles):
    center_x = CAKE_CENTER_X
    cv2.ellipse(frame, (center_x, CAKE_BASE_Y), (200, 30), 0, 0, 360, (230, 230, 230), -1)
    cv2.ellipse(frame, (center_x, CAKE_BASE_Y - 50), (180, 50), 0, 0, 360, (60, 110, 180), -1)
    cv2.ellipse(frame, (center_x, CAKE_BASE_Y - 100), (150, 40), 0, 0, 360, (210, 180, 140), -1)
    cv2.ellipse(frame, (center_x, CAKE_BASE_Y - 120), (155, 30), 0, 0, 360, (255, 255, 255), -1)
    for candle in candles:
        cx, cy = candle["pos"]
        cv2.rectangle(frame, (cx - 5, cy), (cx + 5, cy - 40), (255, 255, 0), -1)
        cv2.line(frame, (cx, cy - 40), (cx, cy - 45), (0, 0, 0), 2)
        if candle["is_lit"]:
            cv2.ellipse(frame, (cx, cy - 55), (8, 12), 0, 0, 360, (0, 255, 255), -1)
            cv2.ellipse(frame, (cx, cy - 55), (4, 8), 0, 0, 360, (0, 165, 255), -1)
        if candle["smoke_alpha"] > 0:
            overlay = frame.copy()
            alpha = candle["smoke_alpha"] / 255.0
            for i, p in enumerate(candle["smoke_pos"]):
                cv2.circle(overlay, (int(p[0]), int(p[1])), 10 - i, (200, 200, 200), -1)
                p[1] -= 1
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            candle["smoke_alpha"] = max(0, candle["smoke_alpha"] - 5)

# ======================================================================================
# --- GESTURE & FEATURE FUNCTIONS ---
# ======================================================================================
def detect_gestures(hand_landmarks):
    gestures = {'pinch': False, 'cursor': None}
    if not hand_landmarks: return gestures

    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    
    gestures['cursor'] = (int(index_tip.x * CAM_WIDTH), int(index_tip.y * CAM_HEIGHT))
    
    pinch_dist = math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)
    if pinch_dist < 0.05:
        gestures['pinch'] = True
        
    return gestures

def apply_virtual_background(frame, rgb_frame, segmenter):
    if BUTTONS['background']['mode'] > 0 and assets['backgrounds']:
        bg_index = BUTTONS['background']['mode'] - 1
        if bg_index < len(assets['backgrounds']):
            bg_image = assets['backgrounds'][bg_index]
            results = segmenter.process(rgb_frame)
            condition = np.stack((results.segmentation_mask,) * 3, axis=-1) > 0.75
            return np.where(condition, frame, bg_image)
    return frame

def draw_ar_props(frame, face_landmarks, assets):
    if not BUTTONS['props']['is_on'] or not face_landmarks: return

    # --- 1. Draw Star-shaped Glasses ---
    left_eye_outer = get_landmark_pos(face_landmarks[33], CAM_WIDTH, CAM_HEIGHT)
    left_eye_inner = get_landmark_pos(face_landmarks[133], CAM_WIDTH, CAM_HEIGHT)
    right_eye_inner = get_landmark_pos(face_landmarks[362], CAM_WIDTH, CAM_HEIGHT)
    right_eye_outer = get_landmark_pos(face_landmarks[263], CAM_WIDTH, CAM_HEIGHT)
    
    left_lens_center = ((left_eye_outer[0] + left_eye_inner[0]) // 2, (left_eye_outer[1] + left_eye_inner[1]) // 2)
    right_lens_center = ((right_eye_outer[0] + right_eye_inner[0]) // 2, (right_eye_outer[1] + right_eye_inner[1]) // 2)
    
    eye_dist = math.hypot(left_eye_inner[0] - right_eye_inner[0], left_eye_inner[1] - right_eye_inner[1])
    star_radius = eye_dist * 0.5

    def draw_star(center, radius):
        points = []
        for i in range(10):
            angle = math.radians(i * 36 - 90) # Start from top
            r = radius if i % 2 == 0 else radius * 0.4
            x = int(center[0] + r * math.cos(angle))
            y = int(center[1] + r * math.sin(angle))
            points.append((x, y))
        return np.array(points, np.int32)

    cv2.fillPoly(frame, [draw_star(left_lens_center, star_radius)], (0, 255, 255)) # Yellow star
    cv2.fillPoly(frame, [draw_star(right_lens_center, star_radius)], (0, 255, 255))

    # --- 2. Draw Festive Moustache ---
    nose_bottom = get_landmark_pos(face_landmarks[2], CAM_WIDTH, CAM_HEIGHT)
    mouth_left = get_landmark_pos(face_landmarks[61], CAM_WIDTH, CAM_HEIGHT)
    mouth_right = get_landmark_pos(face_landmarks[291], CAM_WIDTH, CAM_HEIGHT)
    mouth_width = math.hypot(mouth_left[0] - mouth_right[0], mouth_left[1] - mouth_right[1])
    mouth_center_x = (mouth_left[0] + mouth_right[0]) // 2
    moustache_y = nose_bottom[1] + int(mouth_width * 0.1)
    
    points = np.array([
        [mouth_center_x, moustache_y - int(mouth_width * 0.05)],
        [mouth_left[0], moustache_y],
        [mouth_left[0] - int(mouth_width * 0.15), moustache_y + int(mouth_width * 0.1)],
        [mouth_left[0], moustache_y + int(mouth_width * 0.08)],
        [mouth_center_x, moustache_y + int(mouth_width * 0.12)],
        [mouth_right[0], moustache_y + int(mouth_width * 0.08)],
        [mouth_right[0] + int(mouth_width * 0.15), moustache_y + int(mouth_width * 0.1)],
        [mouth_right[0], moustache_y]
    ], np.int32)
    cv2.fillPoly(frame, [points], (255, 192, 203)) # Festive Pink/Blue color

    # --- 3. Draw Hat ---
    hat_img = assets.get('hat')
    if hat_img is not None:
        forehead = get_landmark_pos(face_landmarks[10], CAM_WIDTH, CAM_HEIGHT)
        temple_l = get_landmark_pos(face_landmarks[454], CAM_WIDTH, CAM_HEIGHT)
        temple_r = get_landmark_pos(face_landmarks[234], CAM_WIDTH, CAM_HEIGHT)
        head_width = int(math.hypot(temple_l[0] - temple_r[0], temple_l[1] - temple_r[1]))
        
        hat_width = int(head_width * 1.5)
        hat_height = int(hat_width * (hat_img.shape[0] / hat_img.shape[1]))
        
        if hat_width > 0 and hat_height > 0:
            resized_hat = cv2.resize(hat_img, (hat_width, hat_height))
            hat_x = forehead[0] - hat_width // 2
            hat_y = forehead[1] - int(hat_height * 0.8) 
            overlay_transparent(frame, resized_hat, hat_x, hat_y)

def run_balloon_pop_game(gestures, game_state, assets):
    if not gestures['cursor']: return
    finger_tip = gestures['cursor']
    for i in range(len(game_state['balloons']) - 1, -1, -1):
        b = game_state['balloons'][i]
        if math.hypot(finger_tip[0] - b['pos'][0], finger_tip[1] - (b['pos'][1] - 22)) < 45:
            game_state['balloons'].pop(i)
            # Score logic removed
            if assets.get('pop'): assets['pop'].play()
            for _ in range(10):
                game_state['effects'].append({'type':'pop', 'pos': list(b['pos']), 'vel': [random.uniform(-5,5), random.uniform(-5,5)], 'life': 15, 'color': b.get('color', (255,0,0))})
            break

def draw_grand_finale(frame, game_state):
    if random.random() < 0.3:
        game_state['effects'].append({'type':'confetti', 'pos':[random.randint(0, CAM_WIDTH), -10], 'vel': [0, random.randint(8,15)], 'life': 200, 'radius': random.randint(5,10), 'color':(random.randint(100,255),random.randint(100,255),random.randint(100,255))})
    if random.random() < 0.05:
        start_x = random.randint(int(CAM_WIDTH*0.2), int(CAM_WIDTH*0.8))
        end_y = random.randint(int(CAM_HEIGHT*0.1), int(CAM_HEIGHT*0.4))
        game_state['effects'].append({'type':'firework_rocket', 'pos': [start_x, CAM_HEIGHT], 'vel':[0, -random.randint(10,15)], 'life': 30, 'target_y': end_y, 'color': (255,255,255)})
    # Moved text to the top
    cv2.putText(frame, "HAPPY BIRTHDAY!!!", (CAM_WIDTH//2 - 450, int(CAM_HEIGHT * 0.15)), cv2.FONT_HERSHEY_TRIPLEX, 2.5, (random.randint(200,255), random.randint(200,255), 0), 5)

# ======================================================================================
# --- MAIN LOGIC & APPLICATION LOOP ---
# ======================================================================================

def main():
    global assets
    hands, face_mesh, segmenter = initialize_libraries()
    assets = load_assets()

    cap = cv2.VideoCapture(0); cap.set(3, CAM_WIDTH); cap.set(4, CAM_HEIGHT)
    
    game_state = {
        'last_gesture_time': 0, 'candles': [], 'balloons': [], 'effects': [],
        'wishing_sequence_active': False, 'wish_start_time': 0,
        'is_photo_countdown': False, 'photo_countdown_start': 0,
        'show_photo_saved_msg_until': 0
    }
    game_state['candles'] = initialize_candle_state()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: continue
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame = apply_virtual_background(frame, rgb_frame, segmenter)

        hand_results = hands.process(rgb_frame)
        hand_landmarks = hand_results.multi_hand_landmarks[0].landmark if hand_results.multi_hand_landmarks else None
        
        gestures = detect_gestures(hand_landmarks)

        face_results = face_mesh.process(rgb_frame)
        face_landmarks = face_results.multi_face_landmarks[0].landmark if face_results.multi_face_landmarks else None

        if gestures['cursor']:
            handle_hand_gestures(gestures, game_state, assets)
            if BUTTONS['balloons']['is_on']:
                run_balloon_pop_game(gestures, game_state, assets)

        if face_landmarks and BUTTONS['cake']['is_on']:
            handle_blow_detection(face_landmarks, game_state)

        if BUTTONS['cake']['is_on']: draw_cake_and_candles(frame, game_state['candles'])
        if BUTTONS['balloons']['is_on']: update_and_draw_balloons(frame, game_state)
        
        draw_ar_props(frame, face_landmarks, assets)
        update_and_draw_other_effects(frame, game_state)
        if game_state['wishing_sequence_active']:
            handle_wishing_sequence(frame, game_state)
        
        draw_buttons(frame, BUTTONS)
        # Score display removed

        handle_photo_capture(frame, game_state)
        
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'): break
        if key == ord('r'):
            reset_state(game_state)
            
    cap.release(); cv2.destroyAllWindows(); pygame.mixer.quit()

# Supporting functions
def initialize_candle_state():
    candles = []
    center_x = CAKE_CENTER_X
    for i in range(NUM_CANDLES):
        candles.append({"pos": (center_x - 100 + i * 50, CAKE_BASE_Y - 120), "is_lit": True, "smoke_alpha": 0, "smoke_pos": []})
    return candles

def reset_state(game_state):
    """Resets the application state to its initial default."""
    print("--- RESETTING STATE ---")
    game_state['last_gesture_time'] = 0
    game_state['candles'] = initialize_candle_state()
    game_state['balloons'] = []
    game_state['effects'] = []
    game_state['wishing_sequence_active'] = False
    game_state['is_photo_countdown'] = False
    game_state['show_photo_saved_msg_until'] = 0
    # Score removed

    for btn in BUTTONS.values():
        btn['is_on'] = False
        if 'mode' in btn:
            btn['mode'] = 0

    pygame.mixer.music.stop()

def handle_hand_gestures(gestures, game_state, assets):
    if time.time() - game_state['last_gesture_time'] < CLICK_COOLDOWN: return
    
    cursor_pos = gestures['cursor']
    if not cursor_pos: return

    if gestures['pinch']:
        for btn_id, btn in BUTTONS.items():
            bx, by, bw, bh = *btn["pos"], *btn["size"]
            if bx < cursor_pos[0] < bx + bw and by < cursor_pos[1] < by + bh:
                if 'mode' in btn: # Background button
                    num_modes = len(assets.get('backgrounds', [])) + 1
                    if num_modes > 1:
                       btn['mode'] = (btn['mode'] + 1) % num_modes
                    print(f"Cycled {btn_id} to mode {btn['mode']}")
                else: # All other buttons
                    if btn_id == 'photo':
                        if not game_state['is_photo_countdown']:
                            game_state['is_photo_countdown'] = True
                            game_state['photo_countdown_start'] = time.time()
                    else:
                        btn['is_on'] = not btn['is_on']
                        if btn_id == 'music':
                            if btn['is_on']: pygame.mixer.music.play(-1)
                            else: pygame.mixer.music.stop()
                        if btn_id == 'balloons' and not btn['is_on']:
                            game_state['balloons'] = [] # Clear balloons, no score to reset
                
                game_state['last_gesture_time'] = time.time()
                print(f"Pinched on {btn_id}")
                break

def handle_blow_detection(face_landmarks, game_state):
    if game_state['wishing_sequence_active']: return
    v_dist = math.hypot(face_landmarks[13].x - face_landmarks[14].x, face_landmarks[13].y - face_landmarks[14].y)
    h_dist = math.hypot(face_landmarks[61].x - face_landmarks[291].x, face_landmarks[61].y - face_landmarks[291].y)
    mar = v_dist / h_dist if h_dist > 0.01 else 0
    if BLOW_MAR_MIN < mar < BLOW_MAR_MAX:
        mouth_pos = get_landmark_pos(face_landmarks[13], CAM_WIDTH, CAM_HEIGHT)
        for candle in game_state['candles']:
            if candle["is_lit"] and math.hypot(mouth_pos[0] - candle['pos'][0], mouth_pos[1] - (candle['pos'][1]-55)) < BLOW_RADIUS:
                candle["is_lit"] = False; candle["smoke_alpha"] = 255
                candle["smoke_pos"] = [[candle["pos"][0] + random.randint(-5, 5), candle["pos"][1] - 55] for _ in range(5)]
        if all(not c['is_lit'] for c in game_state['candles']):
            game_state['wishing_sequence_active'] = True; game_state['wish_start_time'] = time.time()

def update_and_draw_balloons(frame, game_state):
    if random.random() < 0.05:
        game_state['balloons'].append({'pos':[random.randint(50,CAM_WIDTH-50), CAM_HEIGHT+50], 'speed_y': -random.randint(2,5), 'color': (random.randint(100,255), 0, random.randint(100,255))})
    
    for i in range(len(game_state['balloons']) - 1, -1, -1):
        b = game_state['balloons'][i]
        b['pos'][1] += b['speed_y']
        if b['pos'][1] < -100: game_state['balloons'].pop(i)
        else:
            x, y = b['pos']; cv2.ellipse(frame, (x, y), (30, 45), 0, 0, 360, b['color'], -1); cv2.line(frame, (x, y + 45), (x, y + 100), (255,255,255), 2)

def update_and_draw_other_effects(frame, game_state):
    for i in range(len(game_state['effects']) - 1, -1, -1):
        e = game_state['effects'][i]; e['life'] -= 1
        if e['life'] <= 0: game_state['effects'].pop(i); continue
        e['pos'][0] += e.get('vel', [0,0])[0]; e['pos'][1] += e.get('vel', [0,0])[1]
        e_type = e['type']
        if e_type == 'firework_rocket':
            cv2.circle(frame, tuple(int(p) for p in e['pos']), 4, e['color'], -1)
            if e['pos'][1] < e.get('target_y', 0):
                for _ in range(50):
                    angle = random.uniform(0, 2*math.pi); speed = random.uniform(1,6)
                    game_state['effects'].append({'type':'particle', 'pos':list(e['pos']), 'vel':[math.cos(angle)*speed, math.sin(angle)*speed], 'life':40, 'color':(random.randint(100,255),random.randint(100,255),random.randint(100,255))})
                game_state['effects'].pop(i)
        elif e_type in ['particle', 'pop', 'confetti']:
            if e_type == 'particle': e['vel'][1] += 0.2
            cv2.circle(frame, tuple(int(p) for p in e['pos']), e.get('radius', 3), e['color'], -1)

def handle_wishing_sequence(frame, game_state):
    elapsed = time.time() - game_state['wish_start_time']
    if elapsed < 3:
        # Moved text to the top
        cv2.putText(frame, "Make a Wish!", (CAM_WIDTH//2 - 300, int(CAM_HEIGHT * 0.15)), cv2.FONT_HERSHEY_TRIPLEX, 3, (255,255,0), 4)
    elif elapsed < 8:
        draw_grand_finale(frame, game_state)
    else:
        game_state['wishing_sequence_active'] = False; game_state['candles'] = initialize_candle_state(); game_state['effects'] = []

def handle_photo_capture(frame, game_state):
    if game_state['is_photo_countdown']:
        elapsed = time.time() - game_state['photo_countdown_start']
        countdown_val = 3 - int(elapsed)
        if countdown_val > 0:
            cv2.putText(frame, str(countdown_val), (CAM_WIDTH//2-50, CAM_HEIGHT//2), cv2.FONT_HERSHEY_TRIPLEX, 5, (0,255,255), 5)
        elif elapsed < 3.5:
            if not game_state.get('photo_taken', False):
                photo_frame = frame.copy()
                filename=f"birthday_photo_{int(time.time())}.jpg"
                cv2.imwrite(filename, photo_frame)
                print(f"Photo saved as {filename}!")
                game_state['photo_taken'] = True
                game_state['show_photo_saved_msg_until'] = time.time() + 2
        else:
            game_state['is_photo_countdown'] = False
            game_state['photo_taken'] = False

    if time.time() < game_state['show_photo_saved_msg_until']:
        cv2.putText(frame, "Photo Saved!", (CAM_WIDTH//2-150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

if __name__ == '__main__':
    main()

