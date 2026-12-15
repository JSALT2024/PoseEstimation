import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pose_prediction_multiple_people_parallel_v2 as pipeline


class SigningCropTests(unittest.TestCase):
    def test_collapsed_landmarks_use_detector_crop_and_preserve_mapping(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        landmarks = [SimpleNamespace(x=0.25, y=0.5, z=0, visibility=1)] * 33
        pose = SimpleNamespace(detect=lambda _: SimpleNamespace(pose_landmarks=[landmarks]))
        hand = SimpleNamespace(detect=lambda _: SimpleNamespace(hand_landmarks=[], handedness=[]))
        face = SimpleNamespace(detect=lambda _: SimpleNamespace(face_landmarks=[]))
        # Coincident YOLO and MediaPipe landmarks collapse both signing boxes.
        prediction = (np.array([[10, 8, 42, 40]]), np.full((1, 17, 2), 20), np.array([0.9]))
        with patch.object(pipeline, 'yolo_predict_batch', return_value=[prediction]), self.assertLogs(level='WARNING') as logs:
            output = pipeline.predict([image], (hand, pose, face, None))
        self.assertEqual(output['state'], 1)
        result = output['results']
        self.assertEqual(result['cropped_images'][0].shape, (512, 512, 3))
        self.assertEqual(result['sign_space'], [10, 8, 42, 40])
        np.testing.assert_allclose(result['keypoints'][0]['pose_landmarks'][0], [18, 24])
        np.testing.assert_allclose(result['cropped_keypoints'][0]['pose_landmarks'][0], [128, 256])
        self.assertTrue(any('detector box' in line for line in logs.output))

    def test_invalid_detector_box_uses_full_frame(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        for box in [(5, 5, 5, 10), (5, 5, 10, 5), (5, 5, 5, 5)]:
            with self.subTest(box=box), self.assertLogs(level='WARNING'):
                selected = pipeline._signing_box_or_fallback(box, (0, 0, 0, 0), image)
            self.assertEqual(selected, (0, 0, 32, 24))
            crop, padded = pipeline.crop_pad_image(image, selected, border=0)
            self.assertGreater(min(crop.shape[:2]), 0)
            self.assertEqual(padded, [0, -4, 32, 28])


if __name__ == '__main__':
    unittest.main()
