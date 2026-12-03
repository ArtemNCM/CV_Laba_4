'''
Ідентифікація об'єкта на двох знімках земної поверхні різної якості та оперативності:
1. Знімок низької якості - Landsat 9 (Landsat Explorer), аеропорт Бориспіль;
2. Знімок високої якості - Bing Maps / Esri World Imagery, той самий сегмент;
3. Підготовка зображень: фільтрація та корекція кольору (Лр2, Лр3);
4. Виявлення особливих точок SIFT, співставлення FLANN, перевірка RANSAC;
5. Ймовірність ідентифікації = точки об'єкта / придатні точки.

Package                  Version
------------------------ -----------
numpy                    2.5.4
opencv-contrib-python    5.1.0.95
matplotlib               3.11.2

'''

import os
import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

'''
Підготовка зображення до порівняння: приведення до спільного масштабу,
фільтрація шуму та корекція кольору (вирівнювання гістограми CLAHE)
'''

def image_preparation (filename, width=1000):

    img = cv.imread(filename)
    scale = width / img.shape[1]
    img = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    blur = cv.medianBlur(img, 5)
    gray = cv.cvtColor(blur, cv.COLOR_BGR2GRAY)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    plt.subplot(131), plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB)), plt.title('Original')
    plt.xticks([]), plt.yticks([])
    plt.subplot(132), plt.imshow(cv.cvtColor(blur, cv.COLOR_BGR2RGB)), plt.title('medianBlur')
    plt.xticks([]), plt.yticks([])
    plt.subplot(133), plt.imshow(gray_clahe, 'gray'), plt.title('CLAHE')
    plt.xticks([]), plt.yticks([])
    plt.savefig('results/prep_' + os.path.basename(filename)[:-4] + '.png', dpi=150, bbox_inches='tight')
    plt.show()

    return img, gray_clahe

'''
sift - співставлення ознак двох зображень з перевіркою геометрії RANSAC
https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html
https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html

'''

def sift_feature_matching (filename_1, filename_2, title):

    img1, gray1 = image_preparation(filename_1)  # queryImage
    img2, gray2 = image_preparation(filename_2)  # trainImage

    # Initiate SIFT detector
    sift = cv.SIFT_create()

    # find the keypoints and descriptors with SIFT
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # FLANN parameters
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # ratio test as per Lowe's paper
    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)

    # RANSAC: точки, що відповідають спільній геометрії обох знімків
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
    matchesMask = mask.ravel().tolist()

    object_points = int(mask.sum())
    probability = object_points / len(good)

    print(title)
    print('Особливих точок (знімок 1 / знімок 2):', len(kp1), '/', len(kp2))
    print('Придатні точки (Lowe ratio test):', len(good))
    print("Точки об'єкта (RANSAC inliers):", object_points)
    print('Ймовірність ідентифікації: %.3f' % probability)

    draw_params = dict(matchColor=(0, 255, 0),
                       singlePointColor=None,
                       matchesMask=matchesMask,
                       flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    img3 = cv.drawMatches(img1, kp1, img2, kp2, good, None, **draw_params)
    cv.imwrite('results/' + title + '.jpg', img3)

    img3 = cv.resize(img3, None, fx=0.7, fy=0.7)
    cv.imshow(title, img3)
    if cv.waitKey(0) & 0xff == 27:
        cv.destroyAllWindows()

    return probability

# -------------------------- Головні виклики -----------------------------------

if __name__ == '__main__':

    os.makedirs('results', exist_ok=True)

    # 1: ------- Landsat 9 vs Bing Maps ---------------
    sift_feature_matching('photos/boryspil_low_landsat.jpg', 'photos/boryspil_high_bing.jpg',
                          'Landsat_vs_Bing')

    # 2: ------- Landsat 9 vs Esri World Imagery ------
    sift_feature_matching('photos/boryspil_low_landsat.jpg', 'photos/boryspil_high_esri.jpg',
                          'Landsat_vs_Esri')
