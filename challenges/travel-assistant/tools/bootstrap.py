"""Portable setup, credential prompts and local launch. No machine-specific paths."""
import argparse
import getpass
import io
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [('OPENAI_BASE_URL', '模型接口地址（以 /v1 结尾）', False),
          ('OPENAI_MODEL', '模型名称', False), ('OPENAI_API_KEY', '模型 API 密钥', True),
          ('AMAP_KEY', '高德 Web 服务密钥', True)]
OPTIONAL_FIELDS = [('BOCHA_API_KEY', '博查搜索密钥（口碑/机位，可选）', True)]
IMPORTS = 'import fastapi,uvicorn,sqlmodel,httpx,dotenv,chromadb,PIL'
ENV_DEFAULTS = {'MOCK_MODE': 'false', 'LLM_PROVIDER': 'api', 'LLM_DISABLE': '0',
                'APP_HOST': '127.0.0.1', 'APP_PORT': '5045'}
ENV_ASSIGNMENT = re.compile(r"^\s*(?:export[ \t]+)?(?:'[^']+'|[^=\s#]+)([ \t]*=[ \t]*)?")
QUOTED_VALUE = re.compile(r"""(?s)^(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")""")


def update_env_text(original, updates):
    from dotenv.parser import parse_stream

    def quote(value):
        return "'" + value.replace('\\', '\\\\').replace("'", "\\'") + "'"

    lines = []
    written = set()
    for binding in parse_stream(io.StringIO(original)):
        raw = binding.original.string
        if binding.key in updates:
            assignment = ENV_ASSIGNMENT.match(raw)
            prefix = raw[:assignment.end()]
            value = raw[assignment.end():]
            if assignment.group(1):
                quoted = QUOTED_VALUE.match(value)
                if quoted:
                    tail = value[quoted.end():]
                else:
                    comment = re.search(r'[ \t]+#', value)
                    tail = value[comment.start():] if comment else value[len(value.rstrip(' \t\r\n')):]
            else:
                prefix += '='
                tail = value
            raw = prefix + quote(updates[binding.key]) + tail
            written.add(binding.key)
        lines.append(raw)
    text = ''.join(lines)
    for key, value in updates.items():
        if key not in written:
            if text and not text.endswith('\n'):
                text += '\n'
            text += key + '=' + quote(value) + '\n'
    return text

def python_in(root):
    return root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')

def setup(root=ROOT):
    if not (3,10) <= sys.version_info[:2] < (3,14):
        raise RuntimeError('请安装 Python 3.11（支持3.10—3.13），勾选 Add Python to PATH 后重新运行。')
    py=python_in(root)
    if not py.exists():subprocess.run([sys.executable,'-m','venv',str(root/'.venv')],check=True)
    subprocess.run([str(py),'-m','pip','install','--disable-pip-version-check','--no-cache-dir',
                    '--timeout','60','--retries','2','-r',str(root/'requirements-api.txt')],check=True)
    subprocess.run([str(py),'-c',IMPORTS],check=True)
    print('环境安装完成。')

def configure(root=ROOT,input_fn=input,secret_fn=getpass.getpass,deepseek=False):
    from dotenv import dotenv_values
    path=root/'.env'
    first_run = not path.exists()
    source = root / '.env.example' if first_run else path
    original = source.read_bytes().decode('utf-8')
    current = dotenv_values(stream=io.StringIO(original), interpolate=False)
    print('\nDeepSeek 安全配置：文本、视觉与聊天将共用同一密钥。' if deepseek else '\n首次配置 / 修改配置：原四项用于在线规划，博查搜索可选；密钥输入不回显。')
    print('回车保留已有值；首次全部留空可先查看保存的案例。输入 - 清除对应值。')
    updates={}
    for key,label,secret in [*FIELDS, *OPTIONAL_FIELDS]:
        old=current.get(key) or ''
        hint='已配置，回车保留' if secret and old else old if not secret else '未配置'
        entered = (secret_fn if secret else input_fn)(f'{label} [{hint}]：').strip()
        if not entered and key in current:
            continue
        value = '' if entered == '-' else entered
        if current.get(key) == value:
            continue
        if '\n' in value or '\r' in value:raise ValueError('配置不能包含换行符。')
        if key=='OPENAI_BASE_URL' and value and not value.startswith(('https://','http://')):
            raise ValueError('接口地址必须以 https:// 或 http:// 开头。')
        updates[key]=value
    if first_run:
        updates.update({key: value for key, value in ENV_DEFAULTS.items() if key not in current})
    if deepseek:
        merged = {**current, **updates}
        updates.update({
            'INSPIRATION_TEXT_BASE_URL': 'https://api.deepseek.com',
            'INSPIRATION_TEXT_API_KEY': merged.get('OPENAI_API_KEY') or '',
            'INSPIRATION_TEXT_MODEL': 'deepseek-flash',
            'INSPIRATION_VISION_BASE_URL': 'https://api.deepseek.com',
            'INSPIRATION_VISION_API_KEY': merged.get('OPENAI_API_KEY') or '',
            'INSPIRATION_VISION_MODEL': 'deepseek-flash',
            'DEEPSEEK_THINKING': merged.get('DEEPSEEK_THINKING') or 'disabled',
        })
        print('将同时配置 DeepSeek 聊天、攻略文本与截图视觉；密钥输入不会回显。')
    if first_run or updates:
        text = update_env_text(original, updates)
        with tempfile.NamedTemporaryFile(dir=root, prefix='.env.', suffix='.tmp', delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            staging.write_bytes(text.encode('utf-8'))
            if (first_run and path.exists()) or (not first_run and path.read_bytes() != original.encode('utf-8')):
                raise RuntimeError('.env 已在配置期间被修改，请重新运行配置。')
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    current.update(updates)
    complete = all(current.get(key) for key, _, _ in FIELDS)
    print('四项配置已保存。' if complete else '配置已保存，可查看已有案例；完整在线规划需要补齐四项配置。')
    return complete

def launch(root=ROOT,no_browser=False,check_only=False):
    from dotenv import dotenv_values,load_dotenv
    path=root/'.env'
    if not path.exists():configure(root)
    settings=dotenv_values(path);load_dotenv(path,override=True)
    host=settings.get('APP_HOST') or '127.0.0.1';port=int(settings.get('APP_PORT') or '5045')
    if not 1<=port<=65535:raise ValueError('APP_PORT 必须在1—65535之间。')
    complete=all(settings.get(key) for key,_,_ in FIELDS)
    print('运行配置：'+('在线配置已填写（是否有效由实际接口验证）' if complete else '案例预览，在线配置尚未填全'))
    if check_only:return 0
    probe=socket.socket()
    try:probe.bind((host,port))
    except OSError:raise RuntimeError(f'端口 {port} 已占用，请关闭此前的启动窗口，或修改 .env 的 APP_PORT。不会自动结束其他程序。')
    finally:probe.close()
    url=f'http://127.0.0.1:{port}'
    print(f'正在启动：{url}\n保留此窗口；按 Ctrl+C 停止。')
    process=subprocess.Popen([sys.executable,'-m','uvicorn','server.main:app','--host',host,'--port',str(port)],cwd=root)
    def open_when_ready():
        for _ in range(60):
            if process.poll() is not None:return
            try:
                with urllib.request.urlopen(url+'/api/status',timeout=1) as response:
                    if response.status==200:webbrowser.open(url);return
            except Exception:time.sleep(.5)
    if not no_browser:threading.Thread(target=open_when_ready,daemon=True).start()
    try:return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        return 0

def main():
    parser=argparse.ArgumentParser()
    for flag in ['setup','configure','deepseek','no-browser','check']:parser.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.setup:setup();return 0
    if args.configure:configure();return 0
    if args.deepseek:configure(deepseek=True);return 0
    return launch(no_browser=args.no_browser,check_only=args.check)

if __name__=='__main__':
    try:sys.exit(main())
    except (KeyboardInterrupt,EOFError):print('\n已取消，未继续启动。');sys.exit(1)
    except Exception as exc:print('启动失败：'+str(exc));sys.exit(1)
