import unittest
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_and_holdout_control(self):
        app = AppTest.from_file("app.py").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        app.sidebar.slider[0].set_value(60).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)


if __name__ == "__main__":
    unittest.main()
