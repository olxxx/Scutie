import argparse
import html
import importlib.util
import json
import os
import random
import sys
import time
import uuid
from threading import Thread

import numpy as np
import streamlit as st
import torch
from transformers import AutoTokenizer, TextIteratorStreamer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
SESSIONS_FILE = os.path.join(SCRIPT_DIR, "history", "web_sessions.json")
TITLE_MAX_LEN = 16

MODE_CHAT = "chat"
MODE_PRETRAIN = "pretrain"

DEFAULT_GEN_PARAMS = {
    "max_length": 1024,
    "max_new_tokens": 512,
    "temperature": 0.60,
    "top_p": 0.85,
    "top_k": 30,
    "repetition_penalty": 1.05,
}

MODE_DEFAULTS = {
    MODE_CHAT: dict(DEFAULT_GEN_PARAMS),
    MODE_PRETRAIN: dict(DEFAULT_GEN_PARAMS),
}

LANG_TEXTS = {
    "zh": {
        "subtitle": "轻量级双语模型 · 支持 SFT 对话与 Pretrain 续写双模式",
        "folder_label": "模型目录",
        "mode_label": "运行模式",
        "mode_chat": "对话模式 (SFT)",
        "mode_pretrain": "续写模式 (Pretrain)",
        "weight_label": "模型权重",
        "weight_mismatch_chat": "当前为对话模式，但所选权重看起来像预训练权重，建议切换为 SFT 权重。",
        "weight_mismatch_pretrain": "当前为续写模式，但所选权重看起来像 SFT 权重，建议切换为预训练权重。",
        "params_header": "生成参数",
        "history_rounds": "历史对话轮数",
        "history_help": "每轮包含 1 问 1 答；0 表示仅单轮对话",
        "do_sample": "启用采样解码 (do_sample)",
        "max_length": "最大上下文长度 (tokens)",
        "max_new_tokens": "单次最大生成长度",
        "temperature": "温度 (Temperature)",
        "top_p": "Top-p",
        "top_k": "Top-k",
        "rep_penalty": "重复惩罚 (Repetition Penalty)",
        "clear_btn": "清空记录",
        "regen_btn": "重新生成",
        "chat_placeholder": "给 {app_name} 发送消息...",
        "pretrain_placeholder": "输入续写前缀文本（不使用对话模板，{bos_desc}）...",
        "mode_tip_chat": "当前：**对话模式** — 使用 `<|im_start|>user/assistant` 模板与多轮上下文（无 system 与思考标签）。",
        "mode_tip_pretrain": "当前：**续写模式** — 单次纯文本续写（{pretrain_rule}，不携带历史）。",
        "no_folders": "未找到包含可用 `.pth` 权重的模型目录，请检查 `--folder` 参数。",
        "no_weights": "在 `{weight_dir}` 下未找到 `.pth` 权重文件。",
        "prompt_prefix": "提示词",
        "tab_history": "历史会话",
        "tab_settings": "参数设置",
        "new_session_btn": "+ 新建会话",
        "new_session": "新会话",
        "delete_session_tip": "删除会话",
        "pretrain_history_note": "历史会话仅用于对话模式 (SFT)，点击下方会话可切回对话模式。",
    },
    "en": {
        "subtitle": "Lightweight Bilingual LLM · SFT Chat & Pretrain Completion Modes",
        "folder_label": "Model Folder",
        "mode_label": "Mode",
        "mode_chat": "Chat Mode (SFT)",
        "mode_pretrain": "Completion Mode (Pretrain)",
        "weight_label": "Checkpoint",
        "weight_mismatch_chat": "Chat mode is active, but the selected checkpoint looks like a pretrain weight.",
        "weight_mismatch_pretrain": "Completion mode is active, but the selected checkpoint looks like an SFT weight.",
        "params_header": "Generation Settings",
        "history_rounds": "History Rounds",
        "history_help": "1 round = 1 user + 1 assistant turn; 0 = single-turn",
        "do_sample": "Sampling (do_sample)",
        "max_length": "Max Context Length (tokens)",
        "max_new_tokens": "Max New Tokens",
        "temperature": "Temperature",
        "top_p": "Top-p",
        "top_k": "Top-k",
        "rep_penalty": "Repetition Penalty",
        "clear_btn": "Clear History",
        "regen_btn": "Regenerate",
        "chat_placeholder": "Send a message to {app_name}...",
        "pretrain_placeholder": "Enter prompt text to continue (no chat template, {bos_desc})...",
        "mode_tip_chat": "Active: **Chat Mode** — uses `<|im_start|>user/assistant` template with multi-turn history (no system or think tags).",
        "mode_tip_pretrain": "Active: **Completion Mode** — single-turn text continuation ({pretrain_rule}, no history).",
        "no_folders": "No model folder with `.pth` checkpoints found. Please check `--folder`.",
        "no_weights": "No `.pth` checkpoint files found in `{weight_dir}`.",
        "prompt_prefix": "Prompt",
        "tab_history": "History",
        "tab_settings": "Settings",
        "new_session_btn": "+ New Chat",
        "new_session": "New Chat",
        "delete_session_tip": "Delete session",
        "pretrain_history_note": "Session history is for Chat Mode (SFT). Clicking a session switches back to Chat Mode.",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scutie 通用 Web 演示入口（通过 `streamlit run web_demo.py -- [参数]` 传入脚本参数）"
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="模型版本目录名或路径，例如 scutie-v4 / scutie-v2（默认自动探测含权重的最新版本目录）",
    )
    parser.add_argument(
        "--pretrain_name",
        type=str,
        default="scutie_pretrain_1024",
        help="预训练权重文件名或前缀（默认: scutie_pretrain_1024，自动前缀搜寻）",
    )
    parser.add_argument(
        "--sft_name",
        type=str,
        default="scutie_sft_1024",
        help="SFT 对话权重文件名或前缀（默认: scutie_sft_1024，自动前缀搜寻）",
    )
    args, _ = parser.parse_known_args()
    return args


def t(key: str, **kwargs) -> str:
    lang = st.session_state.get("lang", "zh")
    text = LANG_TEXTS.get(lang, LANG_TEXTS["zh"]).get(key, key)
    return text.format(**kwargs) if kwargs else text


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _find_model_file(folder_path: str) -> str | None:
    for rel in (os.path.join("model", "model_scutie.py"), "model_scutie.py"):
        p = os.path.join(folder_path, rel)
        if os.path.isfile(p):
            return p
    return None


def resolve_folder_path(folder_arg: str) -> str:
    if os.path.isabs(folder_arg):
        return os.path.normpath(folder_arg)
    return os.path.normpath(os.path.join(REPO_ROOT, folder_arg))


def discover_weights(weight_dir: str) -> list[str]:
    if not os.path.isdir(weight_dir):
        return []
    return [
        f for f in sorted(os.listdir(weight_dir))
        if f.endswith(".pth")
        and not f.lower().endswith("_resume.pth")
        and os.path.isfile(os.path.join(weight_dir, f))
    ]


def discover_folders(cli_folder: str | None) -> list[tuple[str, str]]:
    """发现所有可用模型目录，返回 [(显示名, 绝对路径), ...]。"""
    found: list[tuple[str, str]] = []
    seen_paths: set[str] = set()

    if cli_folder:
        cli_path = resolve_folder_path(cli_folder)
        if os.path.isdir(cli_path):
            label = os.path.basename(cli_path) or cli_folder
            found.append((label, cli_path))
            seen_paths.add(os.path.normcase(cli_path))

    # 优先探测仓库根目录本身
    if os.path.normcase(REPO_ROOT) not in seen_paths and _find_model_file(REPO_ROOT):
        if discover_weights(os.path.join(REPO_ROOT, "weight")):
            found.append((os.path.basename(REPO_ROOT) or "Scutie", REPO_ROOT))
            seen_paths.add(os.path.normcase(REPO_ROOT))

    for name in sorted(os.listdir(REPO_ROOT), reverse=True):
        full_path = os.path.normpath(os.path.join(REPO_ROOT, name))
        if os.path.normcase(full_path) in seen_paths:
            continue
        if not os.path.isdir(full_path):
            continue
        if discover_weights(os.path.join(full_path, "weight")) and _find_model_file(full_path):
            found.append((name, full_path))
            seen_paths.add(os.path.normcase(full_path))

    return found


def match_weight_index(weights: list[str], mode: str, pretrain_name: str, sft_name: str) -> int:
    """按精确文件名 -> 无后缀文件名 -> 前缀自动搜寻 -> 关键字兜底的优先级匹配权重索引。"""
    if not weights:
        return 0

    query = (sft_name if mode == MODE_CHAT else pretrain_name).strip()
    if query:
        # 1. 精确匹配（先区分大小写，再忽略大小写）
        if query in weights:
            return weights.index(query)
        lower_map = {w.lower(): i for i, w in enumerate(weights)}
        if query.lower() in lower_map:
            return lower_map[query.lower()]

        # 2. 若未带 .pth 后缀，优先精确匹配 <query>.pth
        if not query.lower().endswith(".pth"):
            stem_target = f"{query}.pth".lower()
            if stem_target in lower_map:
                return lower_map[stem_target]

        # 3. 前缀自动搜寻（多个命中时取排序靠后者，便于如 scutie_sft_step 匹配最新步数）
        prefix_matches = [
            i for i, w in sorted(enumerate(weights), key=lambda x: x[1], reverse=True)
            if w.lower().startswith(query.lower())
        ]
        if prefix_matches:
            return prefix_matches[0]

    # 4. 关键字兜底
    preferred = "scutie_sft.pth" if mode == MODE_CHAT else "scutie_pretrain.pth"
    if preferred in weights:
        return weights.index(preferred)
    keyword = "sft" if mode == MODE_CHAT else "pretrain"
    for i, w in enumerate(weights):
        if keyword in w.lower():
            return i
    return 0


def _import_scutie_classes(folder_path: str):
    model_file = _find_model_file(folder_path)
    if not model_file:
        raise FileNotFoundError(f"找不到模型定义文件（model/model_scutie.py 或 model_scutie.py）：{folder_path}")
    mod_name = f"scutie_dynamic_{abs(hash(os.path.normcase(folder_path)))}"
    spec = importlib.util.spec_from_file_location(mod_name, model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块：{model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ScutieConfig, module.ScutieForCausalLM


@st.cache_resource(max_entries=1, show_spinner="正在加载模型权重...")
def load_model_and_tokenizer(folder_path: str, weight_path: str, config_path: str, model_dir: str, device: str):
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"找不到词表目录：{model_dir}")
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"找不到权重文件：{weight_path}")

    ScutieConfig, ScutieForCausalLM = _import_scutie_classes(folder_path)
    tok = AutoTokenizer.from_pretrained(model_dir)
    if os.path.isfile(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = ScutieConfig(**json.load(f))
    else:
        config = ScutieConfig()

    # 严格按 scutie 规范实例化后加载 state_dict（不使用 from_pretrained，避免覆盖非持久化 RoPE 缓冲区）
    model = ScutieForCausalLM(config).to(device)
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, tok


def is_v1_folder(folder_path: str) -> bool:
    return os.path.basename(os.path.normpath(folder_path)).lower() == "scutie-v1"


def build_sft_inputs(
    tok,
    conversation: list[dict[str, str]],
    history_rounds: int,
    max_length: int,
    max_new_tokens: int,
    max_pos: int,
    device: str,
) -> tuple[torch.Tensor, int]:
    """按 eval_sft.py 规则构造对话输入：无 system 段、仅保留最近 history_rounds 轮。"""
    history = conversation[:-1]
    latest_user = conversation[-1:]
    if history_rounds > 0 and history:
        trimmed = history[-(history_rounds * 2):] + latest_user
    else:
        trimmed = latest_user

    prompt = tok.apply_chat_template(trimmed, tokenize=False, add_generation_prompt=True)
    ctx_limit = min(max_length, max_pos)
    input_ids = tok(
        prompt, add_special_tokens=False, truncation=True, max_length=ctx_limit
    ).input_ids
    if not input_ids:
        input_ids = [tok.bos_token_id or 1]

    eff_new_tokens = min(max_new_tokens, max(1, max_pos - len(input_ids)))
    return torch.tensor([input_ids], dtype=torch.long, device=device), eff_new_tokens


def build_pretrain_inputs(
    tok,
    raw_prompt: str,
    max_length: int,
    max_new_tokens: int,
    max_pos: int,
    device: str,
    prepend_bos: bool = True,
) -> tuple[torch.Tensor, int]:
    """构造续写输入：v2+ 加 BOS(1) 前缀，v1 无 BOS 前缀，均不使用对话模板。"""
    encoded = tok.encode(raw_prompt, add_special_tokens=False)
    input_ids = ([1] + encoded) if prepend_bos else encoded
    if not input_ids:
        input_ids = [1] if prepend_bos else [0]

    ctx_limit = min(max_length, max_pos)
    if len(input_ids) >= ctx_limit:
        input_ids = input_ids[-(ctx_limit - 1):]

    eff_new_tokens = min(max_new_tokens, max(1, ctx_limit - len(input_ids)))
    return torch.tensor([input_ids], dtype=torch.long, device=device), eff_new_tokens


def stream_generate(
    model,
    tok,
    input_ids: torch.Tensor,
    gen_params: dict,
    eos_token_id: int,
    pad_token_id: int,
    placeholder,
    prefix_markdown: str = "",
) -> tuple[str, int, float]:
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    errors: list[BaseException] = []

    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "max_new_tokens": gen_params["max_new_tokens"],
        "do_sample": gen_params["do_sample"],
        "temperature": gen_params["temperature"],
        "top_p": gen_params["top_p"] if gen_params["do_sample"] else None,
        "top_k": gen_params["top_k"] if gen_params["do_sample"] else None,
        "repetition_penalty": gen_params["repetition_penalty"],
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
        "streamer": streamer,
    }

    output_holder: dict[str, torch.Tensor] = {}

    def _worker():
        try:
            output_holder["ids"] = model.generate(**gen_kwargs)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            streamer.end()

    start_time = time.time()
    thread = Thread(target=_worker, daemon=True)
    thread.start()

    answer = ""
    for chunk in streamer:
        answer += chunk
        placeholder.markdown(f"{prefix_markdown}{answer}▌")

    thread.join()
    elapsed = max(time.time() - start_time, 1e-4)

    if errors:
        raise errors[0]

    placeholder.markdown(f"{prefix_markdown}{answer}")

    generated_ids = output_holder.get("ids")
    if generated_ids is not None:
        gen_tokens = max(0, int(generated_ids.shape[1] - input_ids.shape[1]))
    else:
        gen_tokens = len(tok.encode(answer, add_special_tokens=False))
    return answer, gen_tokens, elapsed


def _make_session_id() -> str:
    return f"s_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"


def _derive_session_title(messages: list[dict], max_len: int = TITLE_MAX_LEN) -> str:
    for m in messages:
        if m.get("role") == "user":
            clean = " ".join(str(m.get("content", "")).split())
            if clean:
                return (clean[:max_len] + "...") if len(clean) > max_len else clean
    return ""


def _new_empty_session() -> dict:
    return {
        "id": _make_session_id(),
        "title": "",
        "updated_at": time.time(),
        "messages": [],
    }


def load_sft_sessions() -> tuple[list[dict], str]:
    sessions: list[dict] = []
    active_id = ""
    if os.path.isfile(SESSIONS_FILE):
        try:
            with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_list = data.get("sessions", []) if isinstance(data, dict) else []
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                sid = str(item.get("id") or _make_session_id())
                raw_msgs = item.get("messages", [])
                msgs: list[dict] = []
                if isinstance(raw_msgs, list):
                    for m in raw_msgs:
                        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                            entry = {"role": m["role"], "content": str(m.get("content", ""))}
                            if m.get("stats"):
                                entry["stats"] = str(m["stats"])
                            msgs.append(entry)
                sessions.append({
                    "id": sid,
                    "title": _derive_session_title(msgs),
                    "updated_at": float(item.get("updated_at") or time.time()),
                    "messages": msgs,
                })
            if isinstance(data, dict) and isinstance(data.get("active_id"), str):
                active_id = data["active_id"]
        except Exception:
            sessions = []
            active_id = ""

    if not sessions:
        fresh = _new_empty_session()
        return [fresh], fresh["id"]

    if not any(s["id"] == active_id for s in sessions):
        active_id = sessions[0]["id"]
    return sessions, active_id


def save_sft_sessions(sessions: list[dict], active_id: str) -> None:
    try:
        os.makedirs(os.path.dirname(SESSIONS_FILE), exist_ok=True)
        payload = {"active_id": active_id, "sessions": sessions}
        tmp = SESSIONS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, SESSIONS_FILE)
    except OSError:
        pass


def _get_active_session() -> dict:
    sessions: list[dict] = st.session_state.sft_sessions
    active_id: str = st.session_state.active_session_id
    for s in sessions:
        if s["id"] == active_id:
            return s
    if not sessions:
        fresh = _new_empty_session()
        sessions.append(fresh)
    st.session_state.active_session_id = sessions[0]["id"]
    return sessions[0]


def _sync_active_session(touch: bool = False) -> None:
    sessions: list[dict] = st.session_state.sft_sessions
    sess = _get_active_session()
    sess["title"] = _derive_session_title(sess["messages"])
    if touch:
        sess["updated_at"] = time.time()
        if sessions and sessions[0]["id"] != sess["id"]:
            sessions.remove(sess)
            sessions.insert(0, sess)
    save_sft_sessions(sessions, sess["id"])


def _apply_mode_defaults(mode: str) -> None:
    defaults = MODE_DEFAULTS[mode]
    st.session_state["max_length"] = defaults["max_length"]
    st.session_state["max_new_tokens"] = defaults["max_new_tokens"]
    st.session_state["temperature"] = defaults["temperature"]
    st.session_state["top_p"] = defaults["top_p"]
    st.session_state["top_k"] = defaults["top_k"]
    st.session_state["repetition_penalty"] = defaults["repetition_penalty"]


def _init_session_state(folders: list[tuple[str, str]], args: argparse.Namespace) -> None:
    if "lang" not in st.session_state:
        st.session_state.lang = "zh"
    if "mode" not in st.session_state:
        st.session_state.mode = MODE_CHAT
        _apply_mode_defaults(MODE_CHAT)
    if "selected_folder" not in st.session_state and folders:
        default_folder = folders[0][1]
        if not args.folder:
            for _, fpath in folders:
                ws = discover_weights(os.path.join(fpath, "weight"))
                if any("sft" in w.lower() for w in ws):
                    default_folder = fpath
                    break
        st.session_state.selected_folder = default_folder
    if "selected_weight" not in st.session_state and folders:
        cur_folder = st.session_state.selected_folder
        weights = discover_weights(os.path.join(cur_folder, "weight"))
        if weights:
            idx = match_weight_index(weights, st.session_state.mode, args.pretrain_name, args.sft_name)
            st.session_state.selected_weight = weights[idx]
    if "sft_sessions" not in st.session_state:
        sessions, active_id = load_sft_sessions()
        st.session_state.sft_sessions = sessions
        st.session_state.active_session_id = active_id
    if "pretrain_records" not in st.session_state:
        st.session_state.pretrain_records = []
    if "pending_regen" not in st.session_state:
        st.session_state.pending_regen = False


def _ensure_chat_mode(weights: list[str], args: argparse.Namespace) -> None:
    if st.session_state.mode != MODE_CHAT:
        st.session_state.mode = MODE_CHAT
        _apply_mode_defaults(MODE_CHAT)
        if weights:
            idx = match_weight_index(weights, MODE_CHAT, args.pretrain_name, args.sft_name)
            st.session_state.selected_weight = weights[idx]


def render_sidebar(
    folders: list[tuple[str, str]], args: argparse.Namespace
) -> tuple[str, str, str, dict]:
    folder_paths = [p for _, p in folders]
    folder_labels = {p: name for name, p in folders}
    cur_folder = st.session_state.get("selected_folder", folder_paths[0])
    cur_weights = discover_weights(os.path.join(cur_folder, "weight"))

    tab_cfg, tab_hist = st.sidebar.tabs([t("tab_settings"), t("tab_history")])

    with tab_hist:
        if st.button(t("new_session_btn"), use_container_width=True, type="primary"):
            _ensure_chat_mode(cur_weights, args)
            sessions: list[dict] = st.session_state.sft_sessions
            active_sess = _get_active_session()
            if active_sess["messages"]:
                if sessions and not sessions[0]["messages"]:
                    st.session_state.active_session_id = sessions[0]["id"]
                else:
                    fresh = _new_empty_session()
                    sessions.insert(0, fresh)
                    st.session_state.active_session_id = fresh["id"]
            save_sft_sessions(sessions, st.session_state.active_session_id)
            st.rerun()

        if st.session_state.mode == MODE_PRETRAIN:
            st.caption(t("pretrain_history_note"))

        sessions = st.session_state.sft_sessions
        active_id = st.session_state.active_session_id
        for sess in list(sessions):
            sid = sess["id"]
            is_active = (sid == active_id) and (st.session_state.mode == MODE_CHAT)
            title = sess.get("title") or t("new_session")
            c_item, c_del = st.columns([5, 1], gap="small")
            if c_item.button(
                title,
                key=f"sel_{sid}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                _ensure_chat_mode(cur_weights, args)
                st.session_state.active_session_id = sid
                save_sft_sessions(sessions, sid)
                st.rerun()
            if c_del.button("✕", key=f"del_{sid}", help=t("delete_session_tip"), use_container_width=True):
                sessions = [s for s in sessions if s["id"] != sid]
                if not sessions:
                    fresh = _new_empty_session()
                    sessions = [fresh]
                st.session_state.sft_sessions = sessions
                if st.session_state.active_session_id == sid:
                    st.session_state.active_session_id = sessions[0]["id"]
                save_sft_sessions(sessions, st.session_state.active_session_id)
                st.rerun()

    with tab_cfg:
        lang_map = {"中文": "zh", "English": "en"}
        cur_lang = st.session_state.get("lang", "zh")
        lang_choice = st.radio(
            "Language / 语言",
            list(lang_map.keys()),
            index=0 if cur_lang == "zh" else 1,
            horizontal=True,
        )
        if lang_map[lang_choice] != cur_lang:
            st.session_state.lang = lang_map[lang_choice]
            st.rerun()

        st.divider()

        f_index = folder_paths.index(cur_folder) if cur_folder in folder_paths else 0
        selected_folder = st.selectbox(
            t("folder_label"),
            folder_paths,
            index=f_index,
            format_func=lambda p: folder_labels[p],
        )
        if selected_folder != cur_folder:
            st.session_state.selected_folder = selected_folder
            new_weights = discover_weights(os.path.join(selected_folder, "weight"))
            if new_weights:
                idx = match_weight_index(new_weights, st.session_state.mode, args.pretrain_name, args.sft_name)
                st.session_state.selected_weight = new_weights[idx]
            else:
                st.session_state.selected_weight = ""
            st.rerun()

        weights = discover_weights(os.path.join(selected_folder, "weight"))
        if not weights:
            st.error(t("no_weights", weight_dir=os.path.join(selected_folder, "weight")))
            st.stop()

        mode_options = [MODE_CHAT, MODE_PRETRAIN]
        mode_labels = {MODE_CHAT: t("mode_chat"), MODE_PRETRAIN: t("mode_pretrain")}
        prev_mode = st.session_state.mode
        mode = st.radio(
            t("mode_label"),
            mode_options,
            index=mode_options.index(prev_mode),
            format_func=lambda m: mode_labels[m],
        )
        if mode != prev_mode:
            st.session_state.mode = mode
            _apply_mode_defaults(mode)
            idx = match_weight_index(weights, mode, args.pretrain_name, args.sft_name)
            st.session_state.selected_weight = weights[idx]
            st.rerun()

        cur_weight = st.session_state.get("selected_weight", weights[0])
        w_index = (
            weights.index(cur_weight)
            if cur_weight in weights
            else match_weight_index(weights, mode, args.pretrain_name, args.sft_name)
        )
        selected_weight = st.selectbox(t("weight_label"), weights, index=w_index)
        st.session_state.selected_weight = selected_weight

        lower_w = selected_weight.lower()
        if mode == MODE_CHAT and "pretrain" in lower_w:
            st.warning(t("weight_mismatch_chat"))
        elif mode == MODE_PRETRAIN and "sft" in lower_w:
            st.warning(t("weight_mismatch_pretrain"))

        st.divider()
        st.subheader(t("params_header"))

        history_rounds = 0
        if mode == MODE_CHAT:
            history_rounds = st.slider(
                t("history_rounds"), 0, 8, 0, step=1, help=t("history_help")
            )

        do_sample = st.checkbox(t("do_sample"), value=True)
        max_length = st.slider(
            t("max_length"), 256, 2048, key="max_length", step=64
        )
        max_new_tokens = st.slider(
            t("max_new_tokens"), 64, 1536, key="max_new_tokens", step=64
        )
        temperature = st.slider(
            t("temperature"), 0.10, 1.50, key="temperature", step=0.05, disabled=not do_sample
        )
        top_p = st.slider(
            t("top_p"), 0.10, 1.00, key="top_p", step=0.05, disabled=not do_sample
        )
        top_k = st.slider(
            t("top_k"), 0, 100, key="top_k", step=5, disabled=not do_sample
        )
        repetition_penalty = st.slider(
            t("rep_penalty"), 1.00, 1.50, key="repetition_penalty", step=0.01
        )

        st.divider()
        col1, col2 = st.columns(2)
        if col1.button(t("clear_btn"), use_container_width=True):
            if mode == MODE_CHAT:
                active_sess = _get_active_session()
                active_sess["messages"] = []
                active_sess["title"] = ""
                save_sft_sessions(st.session_state.sft_sessions, active_sess["id"])
            else:
                st.session_state.pretrain_records = []
            st.rerun()

        can_regen = bool(_get_active_session()["messages"]) if mode == MODE_CHAT else bool(st.session_state.pretrain_records)
        if col2.button(t("regen_btn"), use_container_width=True, disabled=not can_regen):
            st.session_state.pending_regen = True
            st.rerun()

    gen_params = {
        "history_rounds": history_rounds,
        "do_sample": do_sample,
        "max_length": max_length,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
    }
    return selected_folder, mode, selected_weight, gen_params


def render_chat_mode(model, tok, device: str, app_name: str, gen_params: dict) -> None:
    st.info(t("mode_tip_chat"))
    active_sess = _get_active_session()
    messages = active_sess["messages"]

    prompt_to_run = None
    if st.session_state.pending_regen:
        st.session_state.pending_regen = False
        if messages and messages[-1]["role"] == "assistant":
            messages.pop()
        if messages and messages[-1]["role"] == "user":
            prompt_to_run = messages.pop()["content"]

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("stats"):
                st.caption(msg["stats"])

    user_input = st.chat_input(t("chat_placeholder", app_name=app_name))
    active_prompt = user_input or prompt_to_run
    if not active_prompt:
        return

    with st.chat_message("user"):
        st.markdown(active_prompt)
    messages.append({"role": "user", "content": active_prompt})

    setup_seed(random.randint(0, 2**31 - 1))
    conv_only = [{"role": m["role"], "content": m["content"]} for m in messages]
    input_ids, eff_new = build_sft_inputs(
        tok,
        conv_only,
        gen_params["history_rounds"],
        gen_params["max_length"],
        gen_params["max_new_tokens"],
        model.config.max_position_embeddings,
        device,
    )
    run_params = {**gen_params, "max_new_tokens": eff_new}

    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer, gen_tokens, elapsed = stream_generate(
            model,
            tok,
            input_ids,
            run_params,
            eos_token_id=tok.eos_token_id if tok.eos_token_id is not None else 2,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else 0,
            placeholder=placeholder,
        )
        stats = f"{gen_tokens} tokens · {elapsed:.2f}s · {gen_tokens / elapsed:.1f} tokens/s"
        st.caption(stats)

    messages.append({"role": "assistant", "content": answer, "stats": stats})
    _sync_active_session(touch=True)
    st.rerun()


def render_pretrain_mode(model, tok, device: str, folder_path: str, gen_params: dict) -> None:
    v1_mode = is_v1_folder(folder_path)
    if st.session_state.get("lang", "zh") == "zh":
        bos_desc = "无 BOS 前缀，命中 EOS=0 停止" if v1_mode else "自动加 BOS=1，命中 EOS=2 停止"
    else:
        bos_desc = "no BOS prefix, stops at EOS=0" if v1_mode else "prepends BOS=1, stops at EOS=2"

    st.info(t("mode_tip_pretrain", pretrain_rule=bos_desc))
    records = st.session_state.pretrain_records

    prompt_to_run = None
    if st.session_state.pending_regen:
        st.session_state.pending_regen = False
        if records:
            prompt_to_run = records.pop()["prompt"]

    for rec in records:
        with st.container(border=True):
            st.markdown(f"**{t('prompt_prefix')}**: `{html.escape(rec['prompt'])}`")
            st.markdown(f"{rec['prompt']}{rec['continuation']}")
            if rec.get("stats"):
                st.caption(rec["stats"])

    user_input = st.chat_input(t("pretrain_placeholder", bos_desc=bos_desc))
    active_prompt = user_input or prompt_to_run
    if not active_prompt:
        return

    setup_seed(random.randint(0, 2**31 - 1))
    input_ids, eff_new = build_pretrain_inputs(
        tok,
        active_prompt,
        gen_params["max_length"],
        gen_params["max_new_tokens"],
        model.config.max_position_embeddings,
        device,
        prepend_bos=not v1_mode,
    )
    run_params = {**gen_params, "max_new_tokens": eff_new}

    with st.container(border=True):
        st.markdown(f"**{t('prompt_prefix')}**: `{html.escape(active_prompt)}`")
        placeholder = st.empty()
        continuation, gen_tokens, elapsed = stream_generate(
            model,
            tok,
            input_ids,
            run_params,
            eos_token_id=0 if v1_mode else 2,
            pad_token_id=0,
            placeholder=placeholder,
            prefix_markdown=active_prompt,
        )
        stats = f"{gen_tokens} tokens · {elapsed:.2f}s · {gen_tokens / elapsed:.1f} tokens/s"
        st.caption(stats)

    records.append({"prompt": active_prompt, "continuation": continuation, "stats": stats})


def main() -> None:
    args = parse_args()
    folders = discover_folders(args.folder)

    st.set_page_config(page_title="Scutie Web Demo", layout="centered")

    if not folders:
        st.error(t("no_folders"))
        st.stop()

    _init_session_state(folders, args)
    selected_folder, mode, selected_weight, gen_params = render_sidebar(folders, args)

    app_name = os.path.basename(os.path.normpath(selected_folder)).capitalize()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = os.path.join(selected_folder, "model")
    weight_dir = os.path.join(selected_folder, "weight")
    cfg_in_model = os.path.join(model_dir, "scutie_config.json")
    cfg_in_weight = os.path.join(weight_dir, "scutie_config.json")
    config_path = cfg_in_model if os.path.isfile(cfg_in_model) else cfg_in_weight
    weight_path = os.path.join(weight_dir, selected_weight)

    st.markdown(
        f"""
        <div style="text-align: center; padding-bottom: 8px;">
            <h2 style="margin-bottom: 4px;">{app_name}</h2>
            <p style="color: #888; margin-top: 0; font-size: 0.92rem;">{t("subtitle")} · <code>{selected_weight}</code> ({device})</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, tok = load_model_and_tokenizer(selected_folder, weight_path, config_path, model_dir, device)

    if mode == MODE_CHAT:
        render_chat_mode(model, tok, device, app_name, gen_params)
    else:
        render_pretrain_mode(model, tok, device, selected_folder, gen_params)


if __name__ == "__main__":
    main()
