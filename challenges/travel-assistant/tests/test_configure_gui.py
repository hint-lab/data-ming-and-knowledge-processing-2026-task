import tempfile
import unittest
from pathlib import Path

from dotenv import dotenv_values
from tools.configure_gui import apply_configuration


class ConfigureGuiTests(unittest.TestCase):
    def test_paste_friendly_adapter_uses_safe_atomic_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.env.example').write_text('APP_PORT=5045\n', encoding='utf-8')
            values = {
                'OPENAI_BASE_URL': 'https://api.deepseek.com',
                'OPENAI_MODEL': 'deepseek-flash',
                'OPENAI_API_KEY': 'test-only-secret',
                'AMAP_KEY': 'test-only-map-secret',
                'BOCHA_API_KEY': 'test-only-bocha-secret',
            }
            self.assertTrue(apply_configuration(values, deepseek=True, root=root))
            settings = dotenv_values(root / '.env')
            self.assertEqual(settings['OPENAI_API_KEY'], 'test-only-secret')
            self.assertEqual(settings['INSPIRATION_TEXT_API_KEY'], 'test-only-secret')
            self.assertEqual(settings['INSPIRATION_VISION_API_KEY'], 'test-only-secret')
            self.assertEqual(settings['AMAP_KEY'], 'test-only-map-secret')
            self.assertEqual(settings['BOCHA_API_KEY'], 'test-only-bocha-secret')
            apply_configuration({**values, 'OPENAI_API_KEY': '', 'AMAP_KEY': '', 'BOCHA_API_KEY': ''}, deepseek=True, root=root)
            preserved = dotenv_values(root / '.env')
            self.assertEqual(preserved['OPENAI_API_KEY'], 'test-only-secret')
            self.assertEqual(preserved['AMAP_KEY'], 'test-only-map-secret')
            self.assertEqual(preserved['BOCHA_API_KEY'], 'test-only-bocha-secret')


if __name__ == '__main__':
    unittest.main()
