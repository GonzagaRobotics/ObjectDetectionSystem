import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from keyboard import KeyboardPose


class FakeTagDetector:
    def __init__(self, tags):
        self.tags = tags

    def processor(self, _image):
        return self.tags


class FakeRecognizer:
    def __init__(self):
        self.drawn = []

    def drawImage(self, rvec, tvec, image):
        self.drawn.append((rvec, tvec))
        return image


class KeyboardPoseTests(unittest.TestCase):
    def make_pose(self, tags):
        pose = KeyboardPose.__new__(KeyboardPose)
        pose.CORNERS = {
            0: (0.0, 0.0, 0.0),
            1: (-10.0, 0.0, 0.0),
            2: (-10.0, -10.0, 0.0),
            3: (0.0, -10.0, 0.0),
        }
        pose.CORNER_NAMES = {
            0: "top_right_corner",
            1: "top_left_corner",
            2: "bottom_left_corner",
            3: "bottom_right_corner",
        }
        pose.NAME_TO_ID = {name: corner_id for corner_id, name in pose.CORNER_NAMES.items()}
        pose.DISTANCES = {
            (0, 3): ("y", -1.0, 10.0),
            (1, 0): ("x", 1.0, 10.0),
            (1, 2): ("y", -1.0, 10.0),
            (2, 3): ("x", 1.0, 10.0),
        }
        pose.KEYS = {"test_key": ("top_left_corner", 0.0, 0.0, 0.0)}
        pose.tag_processor = FakeTagDetector(tags)
        pose.vecs = {}
        pose.cameraMatrix = np.array(
            [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
        )
        pose.distCoeffs = np.zeros((1, 5))
        return pose

    def test_infers_all_corners_from_first_visible_marker(self):
        camera_position = np.array([100.0, 50.0, 20.0])
        tags = {0: (camera_position.reshape(3, 1), np.zeros((3, 1)))}
        pose = self.make_pose(tags)

        result = pose.processor(None)

        for corner_id, corner_name in pose.CORNER_NAMES.items():
            expected = camera_position + pose.get_adj(0, corner_id)[0]
            np.testing.assert_allclose(result[corner_name][0], expected)
        self.assertIn("test_key", result)

    def test_infers_every_configured_key_from_one_visible_marker(self):
        config_path = Path(__file__).parents[1] / "keyboard_data" / "demo.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        camera_position = np.array([100.0, 50.0, 20.0])
        pose = self.make_pose(
            {0: (camera_position.reshape(3, 1), np.zeros((3, 1)))}
        )
        pose.KEYS = {
            key: tuple(location)
            for key, location in config["key_locations"].items()
        }

        result = pose.processor(None)

        self.assertTrue(set(pose.KEYS).issubset(result))
        self.assertEqual(
            len([key for key in pose.KEYS if key in result]),
            len(pose.KEYS),
        )

    def test_averages_estimates_from_visible_markers_but_keeps_direct_detection(self):
        camera_position = np.array([100.0, 50.0, 20.0])
        measurement_offset = np.array([1.0, 0.0, 0.0])
        tags = {
            0: (camera_position.reshape(3, 1), np.zeros((3, 1))),
            1: (
                (camera_position + measurement_offset).reshape(3, 1),
                np.zeros((3, 1)),
            ),
        }
        pose = self.make_pose(tags)

        result = pose.processor(None)

        expected_direct = camera_position + pose.get_adj(0, 1)[0] + measurement_offset
        expected_inferred = camera_position + pose.get_adj(0, 2)[0] + measurement_offset / 2
        np.testing.assert_allclose(result[pose.CORNER_NAMES[1]][0], expected_direct)
        np.testing.assert_allclose(result[pose.CORNER_NAMES[2]][0], expected_inferred)

    def test_infers_full_keyboard_from_one_tag_when_other_tag_estimates_conflict(self):
        camera_position = np.array([100.0, 50.0, 20.0])
        tags = {
            0: (camera_position.reshape(3, 1), np.zeros((3, 1))),
            1: (
                (camera_position + np.array([20.0, 0.0, 0.0])).reshape(3, 1),
                np.zeros((3, 1)),
            ),
        }
        pose = self.make_pose(tags)

        result = pose.processor(None)

        for corner_name in pose.CORNER_NAMES.values():
            self.assertIn(corner_name, result)
        self.assertIn("test_key", result)
        self.assertTrue(pose.check_keyboard(result))

    def test_rotation_average_does_not_flip_at_rodrigues_wraparound(self):
        position = np.array([100.0, 50.0, 20.0])
        tags = {
            0: (position.reshape(3, 1), np.array([0.0, 0.0, np.deg2rad(179)])),
            1: (position.reshape(3, 1), np.array([0.0, 0.0, np.deg2rad(-179)])),
        }
        pose = self.make_pose(tags)

        result = pose.processor(None)
        rotation_vector = result[pose.CORNER_NAMES[0]][1]

        self.assertAlmostEqual(abs(rotation_vector[2]), np.pi, delta=0.05)

    def test_uses_current_large_rotation_without_lag(self):
        pose = self.make_pose(
            {0: (np.array([[100.0], [50.0], [20.0]]), np.array([[0.0], [0.0], [np.pi]]))}
        )
        previous_result = {
            pose.CORNER_NAMES[0]: [np.array([100.0, 50.0, 20.0]), np.zeros(3)]
        }
        pose.vecs = previous_result

        result = pose.processor(None)

        angle = np.linalg.norm(result[pose.CORNER_NAMES[0]][1])
        self.assertAlmostEqual(angle, np.pi, delta=0.05)
        self.assertIsNot(result, previous_result)

    def test_uses_current_small_rotation_without_lag(self):
        pose = self.make_pose(
            {
                0: (
                    np.array([[100.0], [50.0], [20.0]]),
                    np.array([[0.0], [0.0], [np.deg2rad(20)]]),
                )
            }
        )
        pose.vecs = {
            pose.CORNER_NAMES[0]: [np.array([100.0, 50.0, 20.0]), np.zeros(3)]
        }

        result = pose.processor(None)

        angle = np.linalg.norm(result[pose.CORNER_NAMES[0]][1])
        self.assertAlmostEqual(angle, np.deg2rad(20), delta=np.deg2rad(0.1))

    def test_uses_current_translation_without_lag(self):
        position = np.array([100.0, 50.0, 20.0])
        pose = self.make_pose(
            {0: (position.reshape(3, 1), np.zeros((3, 1)))}
        )
        pose.processor(None)

        moved_position = position + np.array([10.0, 0.0, 0.0])
        pose.tag_processor.tags = {
            0: (moved_position.reshape(3, 1), np.zeros((3, 1)))
        }
        result = pose.processor(None)

        expected = moved_position
        np.testing.assert_allclose(result[pose.CORNER_NAMES[0]][0], expected)

    def test_testing_processor_draws_axes_for_corners_and_every_key(self):
        pose = self.make_pose({})
        pose.recognizer = FakeRecognizer()
        result = {
            name: [np.array([0.0, 0.0, 10.0]), np.zeros(3)]
            for name in (*pose.CORNER_NAMES.values(), *pose.KEYS)
        }
        pose.processor = lambda _image: result
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        self.assertIs(pose.testingProcessor(image), image)
        self.assertEqual(
            len(pose.recognizer.drawn),
            len(pose.CORNER_NAMES) + len(pose.KEYS),
        )
        first_name = next(iter(result))
        self.assertIs(pose.recognizer.drawn[0][0], result[first_name][1])
        self.assertIs(pose.recognizer.drawn[0][1], result[first_name][0])

    def test_testing_processor_skips_out_of_frame_keys_but_keeps_them_in_result(self):
        pose = self.make_pose({})
        pose.recognizer = FakeRecognizer()
        result = {
            name: [np.array([0.0, 0.0, 10.0]), np.zeros(3)]
            for name in pose.CORNER_NAMES.values()
        }
        result["test_key"] = [np.array([100.0, 0.0, 10.0]), np.zeros(3)]
        pose.processor = lambda _image: result
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        self.assertIs(pose.testingProcessor(image), image)
        self.assertIn("test_key", result)
        self.assertEqual(len(pose.recognizer.drawn), len(pose.CORNER_NAMES))

    def test_processor_returns_no_pose_when_no_known_tag_is_detected(self):
        pose = self.make_pose({})
        previous_pose = {"old_key": [np.zeros(3), np.zeros(3)]}
        pose.vecs = previous_pose

        result = pose.processor(None)

        self.assertEqual(result, {})
        self.assertIs(pose.vecs, previous_pose)

    def test_testing_processor_draws_nothing_when_no_tag_is_detected(self):
        pose = self.make_pose({})
        pose.recognizer = FakeRecognizer()
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        self.assertIs(pose.testingProcessor(image), image)
        self.assertEqual(pose.recognizer.drawn, [])

    def test_get_adj_finds_a_path_between_nonadjacent_corners(self):
        pose = self.make_pose({})

        np.testing.assert_allclose(pose.get_adj(0, 2), [[-10.0, -10.0, 0.0]])

    def test_get_adj_reports_disconnected_corners(self):
        pose = self.make_pose({})
        pose.DISTANCES = {}

        with self.assertRaisesRegex(ValueError, "No distance path"):
            pose.get_adj(0, 2)


if __name__ == "__main__":
    unittest.main()
