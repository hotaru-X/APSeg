import json
import os
import numpy as np
import scipy.io
import cv2 as cv


def mkdir(path):
    try:
        os.makedirs(path)
    except OSError as e:
        return


train_anno = {'classes': ['other','inflammatory','epithelial','spindle-shaped']}
test_anno = {'classes': ['other','inflammatory','epithelial','spindle-shaped']}

num_classes = 4
for root, _, files in os.walk('/segmentor/datasets/consep'):
    for file in files:
        if file.endswith('npy'):
            masks = np.load(f'{root}/{file}')
            print(masks.shape)
            inst_map = masks[:, :, 0]
            type_map = masks[:, :, 1].astype(np.uint8)
            print(inst_map)

            points = [[] for _ in range(num_classes)]
            for pid in np.unique(inst_map)[1:]:
                src = ((inst_map == pid) * 255).astype(np.uint8)

                contours = cv.findContours(src, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
                cnt = max(contours, key=cv.contourArea)

                M = cv.moments(cnt)
                if M['m00']:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                else:
                    dist = cv.distanceTransform(src, cv.DIST_L1, 3)
                    cx, cy = np.argwhere(dist == dist.max())[0, [1, 0]].tolist()

                class_id = type_map[inst_map == pid][0]  # 获取与当前 pid 对应的类别
                if class_id == 3 or class_id == 4: class_id = 3
                if class_id == 5 or class_id == 6 or class_id == 7 :class_id = 4
                print(file,class_id)
                points[class_id-1].append([cx, cy])  # 将坐标保存到相应类别的数组

            if 'Train' in root:
                train_anno[f'/segmentor/datasets/consep/Train/Images/{file}'] = points

            else :
                test_anno[f'/segmentor/datasets/consep/Test/Images/{file}'] = points

np.save('/segmentor/datasets/consep_train_files.npy', list(train_anno.keys())[1:])
np.save('/segmentor/datasets/consep_test_files.npy', list(test_anno.keys())[1:])

mkdir('../../../datasets/consep')
json.dump(train_anno, open('/datasets/consep/train.json', 'w'))
json.dump(test_anno, open('/datasets/consep/test.json', 'w'))
