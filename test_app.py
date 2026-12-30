import unittest

from streamlit.testing.v1 import AppTest


class LaptopAppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(self.app.exception)

    def test_prediction(self):
        app = self.app
        self.assertIn("₹70,490.62", str([m.value for m in app.markdown]))
        app.selectbox[0].select("Dell")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["submitted_specs"]["Brand"], "Dell")
        self.assertNotIn("₹70,490.62", str([m.value for m in app.markdown]))

    def test_brand_filter(self):
        app = self.app
        for brands, count in [(["HP"], 28), ([], 0)]:
            app.multiselect[0].set_value(brands).run()
            self.assertFalse(app.exception)
            rows = app.dataframe[-1].value
            self.assertEqual(len(rows), count)
            self.assertEqual(set(rows.Brand), set(brands))
            expected = f"₹{rows.Price_INR.mean():,.0f}" if count else "—"
            self.assertEqual([m.value for m in app.metric[-3:]],
                             [str(count), str(len(brands)), expected])
