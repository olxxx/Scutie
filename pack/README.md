# Scutie ONNX 便携桌面端

将 Scutie (`139.30M / 18L / 768d / 12Q4KV`) 的 SFT 与 Pretrain 权重导出为混合 FP16 ONNX（含动态 KV Cache，每份约 `292.3 MB`），基于 `onnxruntime + tokenizers + numpy + pywebview`（调用 Windows 系统 Edge WebView2 内核）构建**零 PyTorch 依赖、纯 CPU ~35–43 tokens/s** 的轻量级绿色桌面端应用。

## 目录结构

- `export_onnx.py`：在含 PyTorch 环境中将 `.pth` 权重导出为混合 FP16 动态 KV Cache ONNX，并自动执行 PyTorch vs ONNX Runtime 的 prefill / decode 数值一致性校验。
- `infer_onnx.py`：纯 `onnxruntime + tokenizers + numpy` 推理引擎（也可直接作为终端 CLI 使用）。
- `gui_onnx.py`：`pywebview` 桌面后端桥接脚本（默认 `max_length=1024, max_new_tokens=512, temperature=0.60, top_p=0.85, top_k=30, repetition_penalty=1.05`）。
- `ui.html`：离线前端界面，打包后会原样拷贝到 `dist\scutie\ui.html`；修改配色、文案或默认推理参数直接编辑该文件并重启 `scutie.exe` 即可生效，无需重新打包。
- `vendor/`：离线前端库（`marked`、`highlight.js`、`DOMPurify`），支持标准 Markdown 渲染与代码高亮。
- `build_portable.ps1`：使用独立轻量虚拟环境通过 PyInstaller 打包生成绿色便携文件夹 `dist\scutie\`。

## 导出 ONNX 与打包步骤

```powershell
# 1. 导出 weight/scutie_sft_1024.pth 与 weight/scutie_pretrain_1024.pth 到 pack/model/（需含 torch、onnx、onnxruntime）
python pack/export_onnx.py

# 或自定义指定某个权重导出：
python pack/export_onnx.py --weight weight/scutie_sft_1024.pth --output scutie_sft.onnx

# 2. （可选）纯 CPU 命令行测试 ONNX 推理
python pack/infer_onnx.py --onnx pack/model/scutie_sft.onnx --tokenizer pack/model/tokenizer.json --config pack/model/scutie_config.json

# 3. （可选）打包 Windows 便携桌面端 dist/scutie/scutie.exe
cd pack
powershell -ExecutionPolicy Bypass -File build_portable.ps1
```
