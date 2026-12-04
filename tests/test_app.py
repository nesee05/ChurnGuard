"""Smoke tests. Run from the project root: python -m unittest discover tests"""
import unittest

from streamlit.testing.v1 import AppTest

from src import config, predict
from src.preprocessing import load_data

PAGES = ["1_Dashboard", "2_Data_Explorer", "3_EDA_Analysis", "4_Model_Comparison",
         "5_Churn_Prediction", "6_Risk_Analysis", "7_Reports"]


class TestChurnGuard(unittest.TestCase):
    def setUp(self):
        self.meta = predict.load_metadata()
        self.model = predict.load_model(self.meta["selected_model"])
        self.customer = load_data()[config.FEATURES].iloc[0].to_dict()

    def test_data(self):
        df = load_data()
        self.assertEqual(df.shape, (7043, 21))
        self.assertEqual(int(df["TotalCharges"].isna().sum()), 0)

    def test_prediction_and_explanation(self):
        self.assertEqual(predict.validate(self.customer), [])
        result = predict.predict_one(self.model, self.customer, 0.5)
        self.assertTrue(0 <= result["probability"] <= 1)
        self.assertFalse(predict.explain(self.model, self.customer, self.meta["baseline"]).empty)

    def test_invalid_input(self):
        bad = {**self.customer, "tenure": 0, "TotalCharges": 50.0}
        self.assertTrue(predict.validate(bad))

    def test_pages(self):
        for page in PAGES:
            with self.subTest(page=page):
                # Dashboard links need the full app, so it is run through app.py.
                path = "app.py" if page == "1_Dashboard" else f"pages/{page}.py"
                at = AppTest.from_file(str(config.ROOT / path), default_timeout=60).run()
                self.assertFalse(at.exception, [e.value for e in at.exception])
                self.assertFalse(at.error, [e.value for e in at.error])

    def test_predict_button(self):
        at = AppTest.from_file(str(config.ROOT / "pages/5_Churn_Prediction.py"),
                               default_timeout=60).run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 3)


if __name__ == "__main__":
    unittest.main()
