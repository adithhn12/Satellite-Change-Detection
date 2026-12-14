import os
os.environ["KERAS_BACKEND"] = "torch"

import unittest
import numpy as np
import cv2
import tempfile
import sqlite3
import json

# Import system code
import database as db
import predict as pr
import change_detection as cd
from app import generate_report_pdf, calculate_risk_score, generate_pixel_change_mask, app

class TestSatelliteSystem(unittest.TestCase):
    
    def setUp(self):
        # Create a dummy image for testing (64x64x3 random RGB image)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dummy_img_path = os.path.join(self.temp_dir.name, "test_sat_image.jpg")
        self.dummy_img_path2 = os.path.join(self.temp_dir.name, "test_sat_image2.jpg")
        
        # Draw some mock geographic shapes
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[10:40, 10:40] = [34, 139, 34] # Forest Green block
        img[45:55, :] = [30, 144, 255]    # River Blue strip
        cv2.imwrite(self.dummy_img_path, img)
        
        # Draw slightly modified shape for change detection
        img2 = img.copy()
        img2[10:40, 10:40] = [128, 128, 128] # Replaced forest with residential grey
        cv2.imwrite(self.dummy_img_path2, img2)
        
        # Configure Flask client
        self.app_client = app.test_client()
        
    def tearDown(self):
        self.temp_dir.cleanup()
        
    def test_database_operations(self):
        print("\n--> Testing Database Operations...")
        inserted_id = db.save_change_event(
            old_image_name="before.jpg",
            new_image_name="after.jpg",
            old_class="Forest",
            new_class="Residential",
            old_confidence=92.1,
            new_confidence=87.5,
            change_detected=True,
            impact="Deforestation (Urban Expansion)",
            old_image_url="/static/uploads/before.jpg",
            new_image_url="/static/uploads/after.jpg",
            old_heatmap_url="/static/heatmaps/before_hm.jpg",
            new_heatmap_url="/static/heatmaps/after_hm.jpg",
            change_mask_url="/static/heatmaps/mask.jpg",
            risk_score=85
        )
        self.assertIsNotNone(inserted_id)
        self.assertTrue(inserted_id > 0)
        
        history = db.get_history()
        self.assertTrue(len(history) > 0)
        latest_record = history[0]
        self.assertEqual(latest_record["old_class"], "Forest")
        
        stats = db.get_analytics_stats()
        self.assertTrue(stats["total_events"] > 0)
        self.assertTrue(stats["avg_risk"] > 0)
        
        success = db.delete_change_event(inserted_id)
        self.assertTrue(success)
        
    def test_change_detection_rules_and_risk(self):
        print("\n--> Testing Change Detection Rules and Risk Scoring...")
        res1 = cd.analyze_change("Forest", "Residential")
        self.assertTrue(res1["change_detected"])
        self.assertIn("Deforestation", res1["impact"])
        risk1 = calculate_risk_score("Forest", "Residential", True)
        self.assertEqual(risk1, 85)

    def test_prediction_and_explainability_features(self):
        print("\n--> Testing Model Inference, Grad-CAM, and Change Mask Generation...")
        model = pr.get_or_load_model()
        self.assertIsNotNone(model)
        
        res = pr.predict_single_image(self.dummy_img_path)
        self.assertIn("prediction", res)
        
        heatmap_out_path = os.path.join(self.temp_dir.name, "heatmap_output.jpg")
        pr.generate_gradcam_heatmap(self.dummy_img_path, heatmap_out_path)
        self.assertTrue(os.path.exists(heatmap_out_path))
        
        mask_out_path = os.path.join(self.temp_dir.name, "change_mask.jpg")
        generate_pixel_change_mask(self.dummy_img_path, self.dummy_img_path2, mask_out_path)
        self.assertTrue(os.path.exists(mask_out_path))
        
    def test_autoencoder_restoration_route(self):
        print("\n--> Testing Convolutional Autoencoder Route...")
        with open(self.dummy_img_path, 'rb') as f:
            response = self.app_client.post(
                '/restore',
                data={
                    'image': (f, 'test_image.jpg'),
                    'degradation_type': 'noise'
                },
                content_type='multipart/form-data'
            )
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data["status"], "success")
        self.assertIn("original_url", data)
        self.assertIn("degraded_url", data)
        self.assertIn("restored_url", data)
        self.assertTrue(len(data["autoencoder_layers"]) > 0)
        
    def test_report_pdf_generation(self):
        print("\n--> Testing ReportLab PDF Generation...")
        mock_record = {
            "id": 999,
            "old_image_name": "before.jpg",
            "new_image_name": "after.jpg",
            "old_class": "Forest",
            "new_class": "Residential",
            "old_confidence": 92.1,
            "new_confidence": 87.5,
            "change_detected": 1,
            "impact": "Deforestation (Urban Expansion)",
            "timestamp": "2026-06-20 12:00:00",
            "old_image_url": self.dummy_img_path,
            "new_image_url": self.dummy_img_path2,
            "old_heatmap_url": self.dummy_img_path,
            "new_heatmap_url": self.dummy_img_path2,
            "change_mask_url": self.dummy_img_path2,
            "risk_score": 85
        }
        
        pdf_out_path = os.path.join(self.temp_dir.name, "test_report.pdf")
        generate_report_pdf(mock_record, pdf_out_path)
        self.assertTrue(os.path.exists(pdf_out_path))
        self.assertTrue(os.path.getsize(pdf_out_path) > 0)

if __name__ == "__main__":
    unittest.main()
