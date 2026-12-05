---
name: windows-python-setup
description: 在 Windows 上跑 Python 项目时的编码、虚拟环境、测试与路径排错清单。遇到中文乱码、unittest 找不到模块、路径反斜杠问题时使用。
license: MIT
---

# Windows 上的 Python 项目

## 什么时候用

- 在 Windows 上首次跑一个 Python 项目；
- 中文输出乱码、`ModuleNotFoundError`、路径相关失败。

## 步骤

1. 确认解释器：`python --version`、`where python`。项目有 `.venv` 就用 `.venv\Scripts\python.exe`。
2. 统一编码：运行前设 `$env:PYTHONIOENCODING='utf-8'`；读写文件显式 `encoding="utf-8"`。
3. 跑测试优先 `python -m unittest discover -s tests -t . -v`；项目用 pytest 时 `python -m pytest -q`。
4. 路径用 `pathlib.Path`，不要手拼 `\`；比较路径前先 `resolve()`。
5. 子进程设置 `cwd`，避免依赖调用者的当前目录。

## 常见坑

- 控制台代码页不是 UTF-8 → 中文输出乱码，但文件本身没问题：先确认是显示问题再改代码。
- `python -m unittest tests.test_x` 需要 `tests/__init__.py`；没有就用 discover。
- 长路径/空格路径：命令参数加引号，或改用列表形式调用 subprocess。
- 全局装了多个 Python：`pip` 与 `python` 可能不是同一个，用 `python -m pip`。

## 别做什么

- 不要为了绕过编码问题把源码改成 GBK。
- 不要 `pip install` 一堆包来替代标准库能解决的问题。
- 不要在未确认解释器版本时把「库不兼容」当结论。

## 自检

- 失败是代码问题还是环境问题？换 `python -m ...` 后是否复现？
- 命令在干净 shell 里也能跑吗？
