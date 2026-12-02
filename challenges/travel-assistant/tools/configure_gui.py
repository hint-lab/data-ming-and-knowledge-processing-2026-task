"""Paste-friendly local credential configuration. Secrets are never printed."""
import argparse
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values
from tools.bootstrap import configure


def apply_configuration(values, deepseek=False, root=ROOT):
    public = iter([values['OPENAI_BASE_URL'], values['OPENAI_MODEL']])
    secrets = iter([values['OPENAI_API_KEY'], values['AMAP_KEY'], values.get('BOCHA_API_KEY', '')])
    with contextlib.redirect_stdout(io.StringIO()):
        return configure(root, lambda _: next(public), lambda _: next(secrets), deepseek=deepseek)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deepseek', action='store_true')
    args = parser.parse_args()
    import tkinter as tk
    from tkinter import messagebox, ttk

    env_path = ROOT / '.env'
    source = env_path if env_path.exists() else ROOT / '.env.example'
    current = dotenv_values(source)
    saved = False
    window = tk.Tk()
    window.title('DeepSeek 安全配置' if args.deepseek else '旅游攻略助手 · 接口配置')
    window.geometry('620x470')
    window.resizable(False, False)
    window.protocol('WM_DELETE_WINDOW', window.destroy)

    frame = ttk.Frame(window, padding=22)
    frame.pack(fill='both', expand=True)
    frame.columnconfigure(1, weight=1)
    title = 'DeepSeek 聊天、文本、视觉与搜索配置' if args.deepseek else '模型、高德与搜索接口配置'
    ttk.Label(frame, text=title, font=('Microsoft YaHei UI', 16, 'bold')).grid(row=0, column=0, columnspan=3, sticky='w', pady=(0, 8))
    ttk.Label(frame, text='密钥框支持 Ctrl+V 和右侧“粘贴”按钮；内容以 * 遮挡。').grid(row=1, column=0, columnspan=3, sticky='w', pady=(0, 16))

    rows = [
        ('OPENAI_BASE_URL', '模型接口地址', current.get('OPENAI_BASE_URL') or ('https://api.deepseek.com' if args.deepseek else ''), False),
        ('OPENAI_MODEL', '模型名称', current.get('OPENAI_MODEL') or ('deepseek-flash' if args.deepseek else ''), False),
        ('OPENAI_API_KEY', '模型 API 密钥', '', True),
        ('AMAP_KEY', '高德 Web 服务密钥', '', True),
        ('BOCHA_API_KEY', '博查搜索密钥（口碑/机位，可选）', '', True),
    ]
    variables = {}

    def paste_into(variable):
        try:
            text = window.clipboard_get().strip()
        except tk.TclError:
            return
        variable.set(text)

    for index, (key, label, initial, secret) in enumerate(rows, start=2):
        ttk.Label(frame, text=label).grid(row=index, column=0, sticky='w', padx=(0, 12), pady=8)
        variable = tk.StringVar(value=initial)
        variables[key] = variable
        entry = ttk.Entry(frame, textvariable=variable, width=48, show='*' if secret else '')
        entry.grid(row=index, column=1, sticky='ew', pady=8)
        if secret:
            ttk.Button(frame, text='粘贴', command=lambda v=variable: paste_into(v)).grid(row=index, column=2, padx=(8, 0), pady=8)

    ttk.Label(frame, text='密钥留空表示保留已有值；输入 - 可清除。取消不会修改原配置。',
              foreground='#5d6c63').grid(row=7, column=0, columnspan=3, sticky='w', pady=(6, 16))
    buttons = ttk.Frame(frame)
    buttons.grid(row=8, column=0, columnspan=3, sticky='e')

    def save():
        nonlocal saved
        values = {key: variable.get().strip() for key, variable in variables.items()}
        try:
            apply_configuration(values, deepseek=args.deepseek)
        except Exception as exc:
            messagebox.showerror('配置未保存', str(exc), parent=window)
            return
        saved = True
        window.destroy()

    ttk.Button(buttons, text='取消', command=window.destroy).pack(side='left', padx=(0, 10))
    ttk.Button(buttons, text='保存配置', command=save).pack(side='left')
    window.bind('<Escape>', lambda _: window.destroy())
    window.bind('<Control-Return>', lambda _: save())
    window.update_idletasks()
    x = (window.winfo_screenwidth() - window.winfo_width()) // 2
    y = (window.winfo_screenheight() - window.winfo_height()) // 2
    window.geometry(f'+{x}+{y}')
    window.mainloop()
    return 0 if saved else 2


if __name__ == '__main__':
    sys.exit(main())
