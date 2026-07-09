import os
import numpy as np
import torch
import math
import yaml
from .deep.feature_extractor import Extractor
from .sort.nn_matching import NearestNeighborDistanceMetric
from .sort.preprocessing import non_max_suppression
from .sort.detection import Detection
from .sort.tracker import Tracker

__all__ = ['DeepSort']

class DeepSort(object):
    def __init__(self, model_path, max_dist=0.2, min_confidence=0.3, nms_max_overlap=1.0, max_iou_distance=0.7, max_age=70, n_init=3, nn_budget=100, use_cuda=True):
        self.min_confidence = min_confidence
        self.nms_max_overlap = nms_max_overlap

        if isinstance(model_path, str) and model_path.lower().endswith(('.yaml', '.yml')):
            config_path = model_path
            with open(config_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)

            deepsort_cfg = cfg.get('DEEPSORT', {})
            model_path = deepsort_cfg.get('REID_CKPT', model_path)
            max_dist = deepsort_cfg.get('MAX_DIST', max_dist)
            min_confidence = deepsort_cfg.get('MIN_CONFIDENCE', min_confidence)
            nms_max_overlap = deepsort_cfg.get('NMS_MAX_OVERLAP', nms_max_overlap)
            max_iou_distance = deepsort_cfg.get('MAX_IOU_DISTANCE', max_iou_distance)
            max_age = deepsort_cfg.get('MAX_AGE', max_age)
            n_init = deepsort_cfg.get('N_INIT', n_init)
            nn_budget = deepsort_cfg.get('NN_BUDGET', nn_budget)

            if not os.path.isabs(model_path):
                project_root = os.path.dirname(os.path.dirname(config_path))
                model_path = os.path.join(project_root, model_path)

            self.min_confidence = min_confidence
            self.nms_max_overlap = nms_max_overlap

        self.extractor = Extractor(model_path, use_cuda=use_cuda)

        max_cosine_distance = max_dist
        nn_budget = 100
        metric = NearestNeighborDistanceMetric("cosine", max_cosine_distance, nn_budget)
        self.tracker = Tracker(metric, max_iou_distance=max_iou_distance, max_age=max_age, n_init=n_init)

    def update(self, *args):
        """
        Update tracker. Supports two call signatures:
        1) update(bbox_xywh, confidences, ori_img) where bbox_xywh is [[xc,yc,w,h],...]
        2) update(detections, ori_img) where detections is [[x1,y1,x2,y2,conf],...]
        """
        """Support signatures:
        - update(detections, ori_img) where detection is [x1,y1,x2,y2,conf]
        - update(bbox_xywh, confidences, ori_img)
        """
        if len(args) == 2:
            # (detections, ori_img)
            detections_in, ori_img = args
            # detections_in expected: [[x1,y1,x2,y2,conf], ...]
            bbox_xywh = []
            confidences = []
            for det in detections_in:
                x1, y1, x2, y2, conf = det
                w = x2 - x1
                h = y2 - y1
                xc = x1 + w / 2.0
                yc = y1 + h / 2.0
                bbox_xywh.append([xc, yc, w, h])
                confidences.append(conf)
        elif len(args) == 3:
            bbox_xywh, confidences, ori_img = args
        else:
            raise TypeError('DeepSort.update expects (bbox_xywh, confidences, ori_img) or (detections, ori_img)')

        self.height, self.width = ori_img.shape[:2]
        # generate detections
        features = self._get_features(bbox_xywh, ori_img)
        bbox_tlwh = self._xywh_to_tlwh(bbox_xywh)
        detections = []
        for i, conf in enumerate(confidences):
            if conf <= self.min_confidence:
                continue
            feat = None
            if features is not None and features.size != 0:
                # guard index
                if i < features.shape[0]:
                    feat = features[i]
            detections.append(Detection(bbox_tlwh[i], conf, feat))

        # run on non-maximum supression
        # boxes = np.array([d.tlwh for d in detections])
        # scores = np.array([d.confidence for d in detections])
        # indices = non_max_suppression(boxes, self.nms_max_overlap, scores)
        # detections = [detections[i] for i in indices]

        # update tracker
        self.tracker.predict()
        self.tracker.update(detections)

        # output bbox identities
        outputs = []
        for track in self.tracker.tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            box = track.to_tlwh()
            x1,y1,x2,y2 = self._tlwh_to_xyxy(box)
            track_id = track.track_id
            outputs.append(np.array([x1,y1,x2,y2,track_id], dtype=int))
        if len(outputs) > 0:
            outputs = np.stack(outputs,axis=0)
        return outputs


    """
    TODO:
        Convert bbox from xc_yc_w_h to xtl_ytl_w_h
    Thanks JieChen91@github.com for reporting this bug!
    """
    @staticmethod
    def _xywh_to_tlwh(bbox_xywh):
        if bbox_xywh is None:
            return []
        # normalize to numpy array
        if isinstance(bbox_xywh, torch.Tensor):
            arr = bbox_xywh.cpu().numpy()
        else:
            arr = np.array(bbox_xywh, dtype=float)
        if arr.size == 0:
            return []
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        tl = arr.copy()
        tl[:, 0] = arr[:, 0] - arr[:, 2] / 2.0
        tl[:, 1] = arr[:, 1] - arr[:, 3] / 2.0
        return tl.tolist()


    def _xywh_to_xyxy(self, bbox_xywh):
        x,y,w,h = bbox_xywh
        x1 = max(int(x-w/2),0)
        x2 = min(int(x+w/2),self.width-1)
        y1 = max(int(y-h/2),0)
        y2 = min(int(y+h/2),self.height-1)
        return x1,y1,x2,y2

    def _tlwh_to_xyxy(self, bbox_tlwh):
        """
        TODO:
            Convert bbox from xtl_ytl_w_h to xc_yc_w_h
        Thanks JieChen91@github.com for reporting this bug!
        """
        x,y,w,h = bbox_tlwh
        x1 = max(int(x),0)
        x2 = min(int(x+w),self.width-1)
        y1 = max(int(y),0)
        y2 = min(int(y+h),self.height-1)
        return x1,y1,x2,y2

    def _xyxy_to_tlwh(self, bbox_xyxy):
        x1,y1,x2,y2 = bbox_xyxy
        t = x1
        l = y1
        w = int(x2-x1)
        h = int(y2-y1)
        return t,l,w,h
    
    def _get_features(self, bbox_xywh, ori_img):
        im_crops = []
        for box in bbox_xywh:
            x1,y1,x2,y2 = self._xywh_to_xyxy(box)
            im = ori_img[y1:y2,x1:x2]
            im_crops.append(im)
        if im_crops:
            features = self.extractor(im_crops)
            features = np.array(features)
            if features.ndim == 1:
                features = features.reshape(1, -1)
        else:
            features = np.zeros((0,))
        return features

    def calculateSpeed(self, location1, location2, cnt, flag=0):

        x11, y11, x12, y12 = location1
        x21, y21, x22, y22 = location2

        w1 = x12 - x11
        h1 = y12 - y11
        w2 = x22 - x21
        h2 = y22 - y21

        cx1, cy1 = x11 + w1 / 2, y11 + h1 / 2
        cx2, cy2 = x21 + w2 / 2, y21 + h2 / 2
        dis = math.sqrt(pow(abs(cx2 - cx1), 2) + pow(abs(cy2 - cy1), 2))
        h = (h1 + h2) / 2
        w = (w1 + w2) / 2
        if w1 / h1 >= 2 or w2 / h2 >= 2 or flag == 1:
            dpix = 1.8 / h
            dis = dis * dpix
            v = dis * 3.6 / cnt * self.videoFps
            return v

        dpix = 7.6 / w
        dis = dis * dpix
        v = dis * 3.6 / cnt * self.videoFps
        return v

