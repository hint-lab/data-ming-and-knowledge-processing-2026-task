import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from dotenv import dotenv_values
from tools.bootstrap import configure

class BootstrapTests(unittest.TestCase):
    def test_all_four_fields_and_existing_secret_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.env.example').write_text('APP_PORT=5045\n',encoding='utf-8')
            public=iter(['https://example.invalid/v1','test-model'])
            secrets=iter(['test-key-with-#-and-space x', 'test-map-key', 'test-bocha-key'])
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertTrue(configure(root,lambda prompt:next(public),lambda prompt:next(secrets)))
            settings=dotenv_values(root/'.env')
            self.assertEqual(settings['OPENAI_BASE_URL'],'https://example.invalid/v1')
            self.assertEqual(settings['OPENAI_MODEL'],'test-model')
            self.assertEqual(settings['OPENAI_API_KEY'],'test-key-with-#-and-space x')
            self.assertEqual(settings['AMAP_KEY'],'test-map-key')
            self.assertEqual(settings['BOCHA_API_KEY'],'test-bocha-key')
            self.assertNotIn('test-key',output.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):configure(root,lambda prompt:'',lambda prompt:'')
            self.assertEqual(settings,dotenv_values(root/'.env'))

    def test_bocha_is_prompted_but_not_required_for_online_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.env.example').write_text('APP_PORT=5045\n',encoding='utf-8')
            public=iter(['https://example.invalid/v1','test-model'])
            secrets=iter(['test-openai-key','test-map-key',''])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(configure(root,lambda prompt:next(public),lambda prompt:next(secrets)))
            self.assertEqual(dotenv_values(root/'.env')['BOCHA_API_KEY'],'')

    def test_empty_first_run_is_preview_not_fake_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.env.example').write_text('',encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(configure(root,lambda prompt:'',lambda prompt:''))
            settings=dotenv_values(root/'.env')
            self.assertEqual(settings['MOCK_MODE'],'false')
            self.assertEqual(settings['OPENAI_API_KEY'],'')
            self.assertEqual(settings['AMAP_KEY'],'')
            self.assertEqual(settings['BOCHA_API_KEY'],'')

    def test_configure_preserves_sections_and_existing_runtime_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = root / '.env'
            original = (
                '# Chat settings\r\n'
                'OPENAI_BASE_URL=https://old.example.invalid/v1  # Endpoint\r\n'
                'OPENAI_MODEL=test-model\r\n'
                "OPENAI_API_KEY='old#key' # Secret\r\n"
                'AMAP_KEY=old-map-key\r\n\r\n'
                '# Inspiration and runtime\r\n'
                'INSPIRATION_TEXT_MODEL=deepseek-flash\r\n'
                'INSPIRATION_EMBEDDING_MODEL=test-embedding\r\n'
                'LLM_PROVIDER=hybrid\r\n'
                'LLM_DISABLE=1\r\n'
                'MOCK_MODE=true\r\n'
                'APP_PORT=5021\r\n'
            )
            env.write_bytes(original.encode('utf-8'))
            public = iter(['https://new.example.invalid/v1', ''])
            new_secret = "new'key\\#with space"
            secrets = iter([new_secret, '-', 'test-bocha-key'])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(configure(root, lambda prompt: next(public), lambda prompt: next(secrets)))
            updated = env.read_bytes().decode('utf-8')
            self.assertIn("OPENAI_BASE_URL='https://new.example.invalid/v1'  # Endpoint\r\n", updated)
            self.assertIn(' # Secret\r\n', updated)
            self.assertTrue(updated.split('\r\n\r\n')[1].startswith(original.split('\r\n\r\n')[1]))
            settings = dotenv_values(env)
            self.assertEqual(settings['OPENAI_API_KEY'], new_secret)
            self.assertEqual(settings['AMAP_KEY'], '')
            self.assertEqual(settings['BOCHA_API_KEY'], 'test-bocha-key')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(configure(root, lambda prompt: '', lambda prompt: ''))
            self.assertEqual(env.read_bytes().decode('utf-8'), updated)


    def test_deepseek_profile_shares_secret_without_echo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.env.example').write_text('APP_PORT=5045\n', encoding='utf-8')
            public = iter(['https://api.deepseek.com', 'deepseek-flash'])
            secrets = iter(['test-only-deepseek-secret', 'test-only-map-secret', 'test-only-bocha-secret'])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertTrue(configure(root, lambda prompt: next(public), lambda prompt: next(secrets), deepseek=True))
            settings = dotenv_values(root / '.env')
            for key in ('OPENAI_API_KEY', 'INSPIRATION_TEXT_API_KEY', 'INSPIRATION_VISION_API_KEY'):
                self.assertEqual(settings[key], 'test-only-deepseek-secret')
            for key in ('OPENAI_BASE_URL', 'INSPIRATION_TEXT_BASE_URL', 'INSPIRATION_VISION_BASE_URL'):
                self.assertEqual(settings[key], 'https://api.deepseek.com')
            for key in ('OPENAI_MODEL', 'INSPIRATION_TEXT_MODEL', 'INSPIRATION_VISION_MODEL'):
                self.assertEqual(settings[key], 'deepseek-flash')
            self.assertEqual(settings['AMAP_KEY'], 'test-only-map-secret')
            self.assertEqual(settings['BOCHA_API_KEY'], 'test-only-bocha-secret')
            self.assertEqual(settings['DEEPSEEK_THINKING'], 'disabled')
            self.assertNotIn('test-only-deepseek-secret', output.getvalue())
