'''
Object Tracking динамічного об'єкта на потоковому відео (без методів глибинного навчання):
1. CSRT : кореляційний фільтр з оцінкою надійності каналів та просторових областей;
2. MeanShift : пошук максимуму зворотної проекції кольорової гістограми об'єкта;
3. CamShift : розширення MeanShift, який адаптується до змін розміру та орієнтації об'єкта;
4. Lucas-Kanade : оптичний потік особливих точок об'єкта з перевіркою прямий / зворотний хід.

Відео - Pexels:
1. "A cute ladybug testing her wings" https://www.pexels.com/video/a-cute-ladybug-testing-her-wings-1379833/
2. "A goldfish in a plastic bag" https://www.pexels.com/video/a-goldfish-in-a-plastic-bag-8433815/

https://docs.opencv.org/4.x/d2/d0a/tutorial_introduction_to_tracker.html
https://docs.opencv.org/4.x/d7/d00/tutorial_meanshift.html
https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html

Package                  Version
------------------------ -----------
numpy                    2.5.4
opencv-contrib-python    5.1.0.95

'''

import os
import time
import numpy as np
import cv2 as cv

'''
Цифрова обробка кадру: масштабування 2/3 (960 -> 640 px по ширині) з усередненням пікселів (INTER_AREA)
'''

def get_frame (cap, scaling_factor=2 / 3):

    ret, frame = cap.read()
    if not ret:
        return None

    frame = cv.resize(frame, None, fx=scaling_factor, fy=scaling_factor, interpolation=cv.INTER_AREA)

    return frame

'''
Виділення об'єкта на першому кадрі
'''

def select_object (frame):
    '''
    WARNING! виділіть об'єкт (лише панцир сонечка / рибку) і натисніть ENTER
    '''
    roi = cv.selectROI('Select object', frame, False)
    cv.destroyWindow('Select object')
    if roi[2] == 0 or roi[3] == 0:
        play['stop'] = True
        return None

    return roi

'''
Кольоровий образ об'єкта: маска насичених пікселів та гістограма тону H в моделі HSV
'''

def color_mask (hsv):

    return cv.inRange(hsv, np.array((0., 150., 60.)), np.array((180., 255., 255.)))

def roi_histogram (frame, roi):

    x, y, w, h = roi
    hsv_roi = cv.cvtColor(frame[y:y + h, x:x + w], cv.COLOR_BGR2HSV)
    roi_hist = cv.calcHist([hsv_roi], [0], color_mask(hsv_roi), [180], [0, 180])
    cv.normalize(roi_hist, roi_hist, 0, 255, cv.NORM_MINMAX)

    return roi_hist

'''
Керування показом: прискорення змінює лише затримку відображення кадру,
трекер обробляє кожен кадр - точність та швидкодія методу не змінюються
'''

play = {'speed': 1, 'stop': False}

def show_controls ():

    print('Керування показом (англійська розкладка):')
    print('  f або +  - прискорити відео (x2, x4, x8)')
    print('  s або -  - сповільнити відео')
    print('  ESC      - завершити поточний метод і перейти до наступного')
    print('  q        - зупинити весь показ (або закрити вікно хрестиком)')
    print("  у вікні виділення об'єкта: ENTER - почати, c - скасувати показ")

    return

def show_frame (frame, method, tracked, fps):

    color = (0, 255, 0) if tracked else (0, 0, 255)
    state = 'Tracking' if tracked else 'Lost'
    cv.putText(frame, '%s: %s  %.0f fps  x%d' % (method, state, fps, play['speed']), (20, 30),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv.imshow('Object Tracking', frame)

    key = cv.waitKey(max(30 // play['speed'], 1)) & 0xff
    if key in (ord('f'), ord('+'), ord('=')):
        play['speed'] = min(play['speed'] * 2, 8)
    if key in (ord('s'), ord('-')):
        play['speed'] = max(play['speed'] // 2, 1)
    if key == ord('q') or cv.getWindowProperty('Object Tracking', cv.WND_PROP_VISIBLE) < 1:
        play['stop'] = True

    return key == 27 or play['stop']

# 1. CSRT
def CSRT (filename):

    cap = cv.VideoCapture(filename)
    frame = get_frame(cap)
    roi = select_object(frame)
    if roi is None:
        return None

    # Initialize the tracker
    tracker = cv.TrackerCSRT_create()
    tracker.init(frame, roi)

    frames, tracked, t = 0, 0, 0.0
    while True:
        frame = get_frame(cap)
        if frame is None:
            break

        t0 = time.perf_counter()
        ok, bbox = tracker.update(frame)
        t += time.perf_counter() - t0
        frames += 1

        if ok:
            tracked += 1
            x, y, w, h = [int(v) for v in bbox]
            cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        shot = frame
        if show_frame(frame, 'CSRT', ok, frames / max(t, 1e-6)):
            break

    cv.imwrite('results/' + filename[4:-4] + '_CSRT.jpg', shot)
    cap.release()
    cv.destroyAllWindows()

    return 'CSRT', frames, tracked, frames / max(t, 1e-6)

# 2. MeanShift, 3. CamShift
def Color_Tracking (filename, method):

    cap = cv.VideoCapture(filename)
    frame = get_frame(cap)
    roi = select_object(frame)
    if roi is None:
        return None
    track_window = roi
    roi_hist = roi_histogram(frame, roi)
    roi_area = roi[2] * roi[3]
    term_crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 1)

    frames, tracked, t = 0, 0, 0.0
    while True:
        frame = get_frame(cap)
        if frame is None:
            break

        t0 = time.perf_counter()
        # Calculate the back projection of the histogram
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        dst = cv.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)
        dst &= color_mask(hsv)

        if method == 'MeanShift':
            ret, track_window = cv.meanShift(dst, track_window, term_crit)
        else:
            ret, track_window = cv.CamShift(dst, track_window, term_crit)
            if track_window[2] < 2 or track_window[3] < 2:
                track_window = roi
        t += time.perf_counter() - t0
        frames += 1

        # об'єкт супроводжується, якщо вікно не розповзлося по фону і містить кольоровий образ
        x, y, w, h = track_window
        fill = np.count_nonzero(dst[y:y + h, x:x + w]) / max(w * h, 1)
        ok = w * h < 3 * roi_area and fill > 0.2
        tracked += ok

        if method == 'MeanShift':
            cv.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
        else:
            pts = np.intp(cv.boxPoints(ret))
            cv.polylines(frame, [pts], True, (255, 128, 0), 2)

        shot = frame
        if show_frame(frame, method, ok, frames / max(t, 1e-6)):
            break

    cv.imwrite('results/' + filename[4:-4] + '_' + method + '.jpg', shot)
    cap.release()
    cv.destroyAllWindows()

    return method, frames, tracked, frames / max(t, 1e-6)

# 4. Lucas-Kanade
def Lucas_Kanade (filename):

    cap = cv.VideoCapture(filename)
    frame = get_frame(cap)
    roi = select_object(frame)
    if roi is None:
        return None
    x, y, w, h = roi
    roi_area = w * h

    # Take first frame and find corners in it
    old_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    mask = np.zeros_like(old_gray)
    mask[y:y + h, x:x + w] = 255
    p0 = cv.goodFeaturesToTrack(old_gray, maxCorners=100, qualityLevel=0.01, minDistance=5, mask=mask)

    # Parameters for lucas kanade optical flow
    lk_params = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))

    frames, tracked, t = 0, 0, 0.0
    while True:
        frame = get_frame(cap)
        if frame is None:
            break

        t0 = time.perf_counter()
        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        ok = p0 is not None and len(p0) >= 5
        if ok:
            # прямий та зворотний хід: залишаються точки, що повертаються у вихідне положення
            p1, st, err = cv.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
            p0r, st_r, err = cv.calcOpticalFlowPyrLK(frame_gray, old_gray, p1, None, **lk_params)
            fb = np.abs(p0 - p0r).reshape(-1, 2).max(-1)
            good = (st.ravel() == 1) & (st_r.ravel() == 1) & (fb < 3.0)
            p0 = p1[good].reshape(-1, 1, 2)
            ok = len(p0) >= 5
        old_gray = frame_gray
        t += time.perf_counter() - t0
        frames += 1

        if ok:
            for p in p0.reshape(-1, 2):
                cv.circle(frame, (int(p[0]), int(p[1])), 3, (0, 0, 255), -1)
            bx, by, bw, bh = cv.boundingRect(p0.astype(np.float32))
            cv.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
            # точки розповзлися по фону - об'єкт втрачено
            ok = bw * bh < 3 * roi_area
        tracked += ok

        shot = frame
        if show_frame(frame, 'Lucas-Kanade', ok, frames / max(t, 1e-6)):
            break

    cv.imwrite('results/' + filename[4:-4] + '_Lucas_Kanade.jpg', shot)
    cap.release()
    cv.destroyAllWindows()

    return 'Lucas-Kanade', frames, tracked, frames / max(t, 1e-6)

'''
Дослідження ефективності: частка кадрів із супроводженням об'єкта та швидкодія
'''

def research (title, results):

    if not results:
        return

    print(title)
    print('%-14s %8s %10s %10s %8s' % ('Метод', 'Кадрів', 'Супровід', 'Частка', 'FPS'))
    for method, frames, tracked, fps in results:
        if frames == 0:
            continue
        print('%-14s %8d %10d %9.1f%% %8.0f' % (method, frames, tracked, 100 * tracked / frames, fps))

    return

def tracking (filename, mode):

    results = []

    if (mode == 1 or mode == 5) and not play['stop']:
        print('1 - CSRT')
        results.append(CSRT(filename))

    if (mode == 2 or mode == 5) and not play['stop']:
        print('2 - MeanShift')
        results.append(Color_Tracking(filename, 'MeanShift'))

    if (mode == 3 or mode == 5) and not play['stop']:
        print('3 - CamShift')
        results.append(Color_Tracking(filename, 'CamShift'))

    if (mode == 4 or mode == 5) and not play['stop']:
        print('4 - Lucas-Kanade')
        results.append(Lucas_Kanade(filename))

    return [r for r in results if r is not None]

# -------------------------- Головні виклики -----------------------------------
if __name__ == '__main__':

    videos = {1: ('vid/ladybug.mp4', 'Сонечко на листі малини'),
              2: ('vid/goldfish_bag.mp4', 'Золота рибка в пакеті')}

    print('Оберіть відео :')
    print('1 - Сонечко на листі малини')
    print('2 - Золота рибка в пакеті')
    video = int(input('video:'))

    print('Оберіть метод object tracking :')
    print('1 - CSRT')
    print('2 - MeanShift')
    print('3 - CamShift')
    print('4 - Lucas-Kanade')
    print('5 - Дослідження всіх методів')
    mode = int(input('mode:'))
    show_controls()
    os.makedirs('results', exist_ok=True)

    while True:
        filename, title = videos[video]
        research(title, tracking(filename, mode))
        if play['stop']:
            print('Показ зупинено')
            break

        video = 3 - video
        if input('Показати відео "%s"? (y/n):' % videos[video][1]) != 'y':
            break
