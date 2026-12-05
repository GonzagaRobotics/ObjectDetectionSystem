from typing import Any
from itertools import product
from math import sqrt, pow
import pickle
import json

import cv2
import numpy as np

from processor import Processor
from tag import TagDetector

XYZ_MAP = {
    'x': 0,
    'y': 1,
    'z': 2
}

def distance_formula(a, b):
    total = 0
    for i in range(len(a)):
        total += pow(a[i]-b[i], 2)
    return sqrt(total)

class KeyboardPose(Processor):
    def __init__(self, calibration_file: str, keyboard_consts_file: str):
        with open(keyboard_consts_file, 'r') as file:
            jsonobj = json.load(file)
            self.vecs = {}
            self.marker_size = jsonobj["marker_size"]
            self.CORNERS = {int(k): (float(jsonobj["corners"][k]["coordinates"]["x"]), float(jsonobj["corners"][k]["coordinates"]["y"]), float(jsonobj["corners"][k]["coordinates"]["z"])) for k in jsonobj["corners"]}
            self.CORNER_NAMES = {int(k): jsonobj["corners"][k]["name"] for k in jsonobj["corners"]}
            self.DISTANCES = {}
            self.NAME_TO_ID = {self.CORNER_NAMES[k]: k for k in self.CORNER_NAMES}
            for i in jsonobj["distances"]:
                for j in jsonobj["distances"][i]:
                    self.DISTANCES[(int(i), (int(j)))] = ((jsonobj["distances"][i][j]["axis"]), float(jsonobj["distances"][i][j]["direction"]), float(jsonobj["distances"][i][j]["value"]))
            self.KEYS = {}
            for key in jsonobj["key_locations"]:
                self.KEYS[key] = tuple(jsonobj["key_locations"][key])
            self.tag_processor = TagDetector(calibration_file, self.marker_size)
            self.recognizer = self.tag_processor.recognizer
            with open(calibration_file, "rb") as f:
                params = pickle.load(f)
                self.cameraMatrix = params[0]
                self.distCoeffs = params[1]

    def refresh(self, img: cv2.Mat):
        return super().refresh(img)

    # in cm
    TOLERANCE = 2
    KEY_TOLERANCE = 2

    def get_adj(self, from_id, to_id):
        if from_id == to_id:
            return np.zeros((1, 3))

        pending = [(from_id, np.zeros(3))]
        visited = {from_id}
        while pending:
            current, offset = pending.pop(0)
            for first, second in self.DISTANCES:
                if first == current:
                    neighbor, sign = second, 1
                elif second == current:
                    neighbor, sign = first, -1
                else:
                    continue
                if neighbor in visited:
                    continue

                axis, direction, distance = self.DISTANCES[(first, second)]
                step = np.zeros(3)
                step[XYZ_MAP[axis]] = sign * direction * distance
                step[2] = self.CORNERS[neighbor][2] - self.CORNERS[current][2]
                neighbor_offset = offset + step
                if neighbor == to_id:
                    return neighbor_offset.reshape(1, 3)
                visited.add(neighbor)
                pending.append((neighbor, neighbor_offset))

        raise ValueError(f"No distance path between corners {from_id} and {to_id}")

    @staticmethod
    def _average_rotations(rotations):
        rotation_sum = np.sum(rotations, axis=0)
        u, _, vh = np.linalg.svd(rotation_sum)
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(u @ vh)
        return u @ correction @ vh

    @staticmethod
    def _rotation_vector(rotation):
        vector, _ = cv2.Rodrigues(rotation)
        return vector.reshape(3)

    def check_keyboard(self, keys: dict):
        for key in self.DISTANCES:
            if self.CORNER_NAMES[key[0]] in keys and self.CORNER_NAMES[key[1]] in keys:
                distance = distance_formula(keys[self.CORNER_NAMES[key[0]]][0], keys[self.CORNER_NAMES[key[1]]][0])
                if abs(distance-self.DISTANCES[key][-1]) > self.TOLERANCE:
                    return False
        return True

    def check_keys(self, keys: dict):
        results = {}
        for x, y in product(self.KEYS, self.KEYS):
            if x in keys and y in keys:
                x_res: tuple[Any, ...] = self.KEYS[x]
                y_res = self.KEYS[y]
                adj = self.get_adj(self.NAME_TO_ID[x_res[0]], self.NAME_TO_ID[y_res[0]])[0]
                y_res = np.asarray([y_res[1]+adj[0], y_res[2]+adj[1], y_res[3]+adj[2]])
                x_res = np.asarray(x_res[1:])

                x_pre = keys[x][0][0]
                y_pre = keys[y][0][0]
                y_pre = np.asarray(y_pre)
                x_pre = np.asarray(x_pre)
                distance_a = distance_formula(x_pre, y_pre)
                distance_b = distance_formula(x_res, y_res)

                if abs(distance_a-distance_b) > self.KEY_TOLERANCE:
                    print("failed at ", x, y, abs(distance_a-distance_b))
                    results[x] = False
                    results[y] = False
                else:
                    results[x] = True
                    results[y] = True
        return results
    def processor(self, mat: cv2.Mat):
        self.tags = self.tag_processor.processor(mat)
        estimates = {corner_id: [] for corner_id in self.CORNERS}
        direct_estimates = {}
        rotations = []
        single_tag_estimates = None
        for id in self.tags:
            if id in self.CORNERS and id in self.CORNER_NAMES:
                new_rvec = np.asarray(self.tags[id][1]).reshape(3, 1)
                tvec = np.asarray(self.tags[id][0]).reshape(3, 1)
                R, _ = cv2.Rodrigues(new_rvec)
                rotations.append(R)
                source_corner = np.asarray(self.CORNERS[id])
                tag_estimates = {}
                for to_id in self.CORNERS:
                    offset = self.get_adj(id, to_id)[0]
                    point = R @ (source_corner + offset).reshape(3, 1) + tvec
                    estimates[to_id].append(point.reshape(3))
                    tag_estimates[self.CORNER_NAMES[to_id]] = [
                        point.reshape(3),
                        new_rvec.reshape(3),
                    ]
                    if to_id == id:
                        direct_estimates[to_id] = point.reshape(3)
                if single_tag_estimates is None:
                    single_tag_estimates = tag_estimates

        if not rotations:
            return {}

        rotation = self._average_rotations(rotations)
        new_vecs = {}
        for corner_id, name in self.CORNER_NAMES.items():
            if not estimates[corner_id]:
                continue
            point = direct_estimates[corner_id] if corner_id in direct_estimates else np.mean(estimates[corner_id], axis=0)
            new_vecs[name] = [point, self._rotation_vector(rotation)]

        if not self.check_keyboard(new_vecs):
            new_vecs = single_tag_estimates

        if new_vecs:
            for key in self.KEYS:
                key_name = self.KEYS[key][0]
                if key_name in new_vecs:
                    rotation = cv2.Rodrigues(new_vecs[key_name][1])[0]
                    position = np.asarray(new_vecs[key_name][0]).reshape(3, 1)
                    offset = np.asarray(self.KEYS[key][1:]).reshape(3, 1)
                    new_vecs[key] = [(rotation @ offset + position).reshape(1, 3), new_vecs[key_name][1]]
            self.vecs = new_vecs

        return self.vecs

    def _pose_axes_in_image(self, tvec, rvec, image_shape):
        height, width = image_shape[:2]
        axis_points = np.vstack((np.zeros(3), np.eye(3)))
        rotation, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3, 1))
        camera_points = (
            rotation @ axis_points.T + np.asarray(tvec).reshape(3, 1)
        ).T
        if np.any(camera_points[:, 2] <= 0):
            return False

        image_points, _ = cv2.projectPoints(
            axis_points,
            np.asarray(rvec).reshape(3, 1),
            np.asarray(tvec).reshape(3, 1),
            self.cameraMatrix,
            self.distCoeffs[0],
        )
        image_points = image_points.reshape(-1, 2)
        return bool(
            np.isfinite(image_points).all()
            and np.all(image_points[:, 0] >= 0)
            and np.all(image_points[:, 0] < width)
            and np.all(image_points[:, 1] >= 0)
            and np.all(image_points[:, 1] < height)
        )

    def testingProcessor(self, img: cv2.Mat) -> cv2.Mat:
        result = self.processor(img)
        if result:
            for tvec, rvec in result.values():
                if self._pose_axes_in_image(tvec, rvec, img.shape):
                    img = self.recognizer.drawImage(rvec, tvec, img)
        # return self.tag_processor.testingProcessor(img)
        return img
