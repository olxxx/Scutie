import json
import os
import re
import threading
import time
import webview

from infer_onnx import ScutieOnnxEngine, get_app_dir

DEFAULT_PARAMS = {
    "history_rounds": 0,
    "do_sample": True,
    "max_length": 1024,
    "max_new_tokens": 512,
    "temperature": 0.60,
    "top_p": 0.85,
    "top_k": 30,
    "repetition_penalty": 1.05,
}


def load_ui_html() -> str:
    app_dir = get_app_dir()
    candidates = [
        os.path.join(app_dir, "ui.html"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui.html"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            base_dir = os.path.dirname(path)
            with open(path, "r", encoding="utf-8") as f:
                html_str = f.read()

            # 内联本地 vendor/*.css 与 vendor/*.js，保证 pywebview 离线直接加载且 ui.html 保持简洁可读
            def _inline_css(m: re.Match) -> str:
                rel = m.group(1).replace("/", os.sep)
                css_path = os.path.join(base_dir, rel)
                if os.path.isfile(css_path):
                    with open(css_path, "r", encoding="utf-8") as cf:
                        return f"<style>\n{cf.read()}\n</style>"
                return m.group(0)

            def _inline_js(m: re.Match) -> str:
                rel = m.group(1).replace("/", os.sep)
                js_path = os.path.join(base_dir, rel)
                if os.path.isfile(js_path):
                    with open(js_path, "r", encoding="utf-8") as jf:
                        js_code = re.sub(r"</(script)", r"<\/\1", jf.read(), flags=re.IGNORECASE)
                        return f"<script>\n{js_code}\n</script>"
                return m.group(0)

            html_str = re.sub(
                r'<link\s+rel="stylesheet"\s+href="(vendor/[^"]+)"\s*/?>',
                _inline_css,
                html_str,
            )
            html_str = re.sub(
                r'<script\s+src="(vendor/[^"]+)"\s*>\s*</script>',
                _inline_js,
                html_str,
            )
            return html_str
    raise FileNotFoundError(f"找不到界面文件 ui.html（已搜寻: {candidates}）")


def discover_onnx_weights(model_dir: str) -> list[str]:
    if not os.path.isdir(model_dir):
        return []
    return sorted(
        f for f in os.listdir(model_dir)
        if f.lower().endswith(".onnx") and os.path.isfile(os.path.join(model_dir, f))
    )


def match_weight(weights: list[str], mode: str) -> str:
    if not weights:
        return ""
    preferred = "scutie_sft.onnx" if mode == "chat" else "scutie_pretrain.onnx"
    if preferred in weights:
        return preferred
    kw = "sft" if mode == "chat" else "pretrain"
    for w in weights:
        if kw in w.lower():
            return w
    return weights[0]


class ScutieBridge:
    def __init__(self):
        # 私有属性必须以 _ 开头，避免 pywebview 递归扫描 window/COM 对象导致报错或延迟 pywebviewready
        self._app_dir = get_app_dir()
        self._model_dir = os.path.join(self._app_dir, "model")
        if not os.path.isdir(self._model_dir) and os.path.isdir(os.path.join(self._app_dir, "pack", "model")):
            self._model_dir = os.path.join(self._app_dir, "pack", "model")

        self._weights = discover_onnx_weights(self._model_dir)
        self._selected_weight = match_weight(self._weights, "chat")
        self._engine: ScutieOnnxEngine | None = None
        self._loaded_path = ""
        self._engine_lock = threading.Lock()
        self._history_file = os.path.join(self._app_dir, "history", "sessions.json")
        self._history_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._gen_seq = 0
        self._window: webview.Window | None = None

    @staticmethod
    def _sanitize_sessions(raw_sessions) -> list[dict]:
        cleaned: list[dict] = []
        if not isinstance(raw_sessions, list):
            return cleaned
        for item in raw_sessions:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("id") or "").strip()
            if not sid:
                continue
            raw_msgs = item.get("messages", [])
            msgs: list[dict] = []
            if isinstance(raw_msgs, list):
                for m in raw_msgs:
                    if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                        entry = {"role": m["role"], "content": str(m.get("content", ""))}
                        if m.get("stats"):
                            entry["stats"] = str(m["stats"])
                        msgs.append(entry)
            cleaned.append({
                "id": sid,
                "title": str(item.get("title") or ""),
                "updated_at": float(item.get("updated_at") or time.time()),
                "messages": msgs,
            })
        return cleaned

    def _load_sessions(self) -> dict:
        with self._history_lock:
            if not os.path.isfile(self._history_file):
                return {"active_id": "", "sessions": []}
            try:
                with open(self._history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    return {"active_id": "", "sessions": []}
                sessions = self._sanitize_sessions(data.get("sessions", []))
                active_id = str(data.get("active_id") or "")
                return {"active_id": active_id, "sessions": sessions}
            except Exception:
                return {"active_id": "", "sessions": []}

    def save_sessions(self, payload: dict) -> bool:
        if not isinstance(payload, dict):
            return False
        sessions = self._sanitize_sessions(payload.get("sessions", []))
        active_id = str(payload.get("active_id") or "")
        with self._history_lock:
            try:
                os.makedirs(os.path.dirname(self._history_file), exist_ok=True)
                tmp = self._history_file + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(
                        {"active_id": active_id, "sessions": sessions},
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
                os.replace(tmp, self._history_file)
                return True
            except OSError:
                return False

    def _eval(self, js_code: str) -> None:
        if self._window is not None:
            try:
                self._window.evaluate_js(js_code)
            except Exception:
                pass

    def get_init_state(self) -> dict:
        self._weights = discover_onnx_weights(self._model_dir)
        if self._selected_weight not in self._weights:
            self._selected_weight = match_weight(self._weights, "chat")
        return {
            "weights": self._weights,
            "selected_weight": self._selected_weight,
            "model_dir": self._model_dir,
            "defaults": DEFAULT_PARAMS,
            "history": self._load_sessions(),
        }

    def switch_weight(self, weight_name: str) -> None:
        if not weight_name:
            return
        weight_path = os.path.join(self._model_dir, weight_name)
        if weight_path == self._loaded_path and self._engine is not None:
            self._eval(f"window.onModelReady({json.dumps(weight_name)})")
            return

        self._eval(f"window.onModelLoading({json.dumps(weight_name)})")

        def _load():
            try:
                with self._engine_lock:
                    tok_path = os.path.join(self._model_dir, "tokenizer.json")
                    cfg_path = os.path.join(self._model_dir, "scutie_config.json")
                    eng = ScutieOnnxEngine(weight_path, tok_path, cfg_path)
                    self._engine = eng
                    self._loaded_path = weight_path
                    self._selected_weight = weight_name
                self._eval(f"window.onModelReady({json.dumps(weight_name)})")
            except Exception as exc:
                self._eval(f"window.onModelError({json.dumps(str(exc))})")

        threading.Thread(target=_load, daemon=True).start()

    def stop_generate(self) -> None:
        self._stop_event.set()

    def abort_generate(self) -> None:
        self._gen_seq += 1
        self._stop_event.set()

    def start_generate(self, payload: dict) -> None:
        if self._engine is None:
            self._eval(f"window.onStreamDone({json.dumps({'text': '[Model not loaded]', 'stats': '', 'aborted': False})})")
            return

        self._gen_seq += 1
        my_seq = self._gen_seq
        self._stop_event.clear()

        mode = payload.get("mode", "chat")
        params = payload.get("params", DEFAULT_PARAMS)

        def _worker():
            text, cnt, elapsed = "", 0, 0.0
            try:
                with self._engine_lock:
                    if mode == "chat":
                        conv = payload.get("conversation", [])
                        input_ids, eff_new = self._engine.build_sft_inputs(
                            conv,
                            history_rounds=int(params.get("history_rounds", 0)),
                            max_length=int(params.get("max_length", 512)),
                            max_new_tokens=int(params.get("max_new_tokens", 512)),
                        )
                    else:
                        raw_prompt = payload.get("prompt", "")
                        input_ids, eff_new = self._engine.build_pretrain_inputs(
                            raw_prompt,
                            max_length=int(params.get("max_length", 512)),
                            max_new_tokens=int(params.get("max_new_tokens", 512)),
                        )

                    def _on_tok(cur_text: str, tok_cnt: int, el: float):
                        if my_seq != self._gen_seq or self._stop_event.is_set():
                            return
                        stats = f"{tok_cnt} tokens · {el:.2f}s · {tok_cnt / el:.1f} tokens/s"
                        self._eval(f"window.onStreamUpdate({json.dumps({'text': cur_text, 'stats': stats})})")

                    text, cnt, elapsed = self._engine.generate_from_ids(
                        input_ids,
                        max_new_tokens=eff_new,
                        do_sample=bool(params.get("do_sample", True)),
                        temperature=float(params.get("temperature", 0.70)),
                        top_p=float(params.get("top_p", 0.85)),
                        top_k=int(params.get("top_k", 40)),
                        repetition_penalty=float(params.get("repetition_penalty", 1.05)),
                        on_update=_on_tok,
                        stop_event=self._stop_event,
                    )
            except Exception as exc:
                text = f"[Error] {exc}"

            aborted = (my_seq != self._gen_seq)
            stats = f"{cnt} tokens · {elapsed:.2f}s · {cnt / max(elapsed, 1e-4):.1f} tokens/s" if cnt > 0 else ""
            self._eval(f"window.onStreamDone({json.dumps({'text': text, 'stats': stats, 'aborted': aborted})})")

        threading.Thread(target=_worker, daemon=True).start()


def find_icon_path() -> str | None:
    app_dir = get_app_dir()
    for path in (
        os.path.join(app_dir, "scutie.ico"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "scutie.ico"),
    ):
        if os.path.isfile(path):
            return path
    return None


def main():
    bridge = ScutieBridge()
    html_str = load_ui_html()
    win = webview.create_window(
        "Scutie",
        html=html_str,
        js_api=bridge,
        width=1120,
        height=760,
        min_size=(820, 600),
        text_select=True,
    )
    bridge._window = win
    win.events.closing += lambda: bridge.abort_generate()
    icon_path = find_icon_path()
    webview.start(debug=False, icon=icon_path)


if __name__ == "__main__":
    main()
