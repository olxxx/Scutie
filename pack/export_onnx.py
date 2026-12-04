import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
SCUTIE_ROOT = os.path.dirname(PACK_DIR)
DEFAULT_MODEL_DIR = SCUTIE_ROOT


def import_scutie_module(model_dir: str):
    candidates = [
        os.path.join(model_dir, "model", "model_scutie.py"),
        os.path.join(model_dir, "model_scutie.py"),
    ]
    model_file = next((p for p in candidates if os.path.isfile(p)), None)
    if not model_file:
        raise FileNotFoundError(f"找不到模型结构定义文件: {candidates}")
    spec = importlib.util.spec_from_file_location("scutie_dynamic_model", model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OnnxAttention(nn.Module):
    """ONNX-friendly Scutie Attention (supports FP16 weights with FP32 softmax/sigmoid)."""

    def __init__(self, orig_attn, apply_rotary_fn, repeat_kv_fn):
        super().__init__()
        self.orig = orig_attn
        self.apply_rotary_fn = apply_rotary_fn
        self.repeat_kv_fn = repeat_kv_fn
        self.scale = 1.0 / (orig_attn.head_dim ** 0.5)

    def forward(self, x, cos, sin, past_k, past_v, causal_mask):
        B, T, _ = x.shape
        qkv = self.orig.Wqkvg(x)
        Q, K, V, gate = qkv.split(
            [self.orig.q_dim, self.orig.kv_dim, self.orig.kv_dim, self.orig.gate_dim],
            dim=-1,
        )
        gate = gate.view(B, T, self.orig.n_local_heads, 1)

        Q = Q.view(B, T, self.orig.n_local_heads, self.orig.head_dim).transpose(1, 2)
        K = K.view(B, T, self.orig.n_local_kv_heads, self.orig.head_dim).transpose(1, 2)
        V = V.view(B, T, self.orig.n_local_kv_heads, self.orig.head_dim).transpose(1, 2)

        Q, K = self.orig.q_norm(Q), self.orig.k_norm(K)
        Q, K = self.apply_rotary_fn(Q, K, cos, sin)

        K = torch.cat([past_k, K], dim=2)
        V = torch.cat([past_v, V], dim=2)
        present_k, present_v = K, V

        K_rep = self.repeat_kv_fn(K, self.orig.n_rep)
        V_rep = self.repeat_kv_fn(V, self.orig.n_rep)

        scores = torch.matmul(Q, K_rep.transpose(-2, -1)).float() * self.scale
        scores = scores + causal_mask
        attn_weights = F.softmax(scores, dim=-1).to(Q.dtype)
        output = torch.matmul(attn_weights, V_rep)

        output = output.transpose(1, 2).contiguous()
        output = output * torch.sigmoid(gate.float()).to(output.dtype)
        output = output.view(B, T, -1)
        output = self.orig.o_proj(output)
        return output, present_k, present_v


class OnnxScutieWrapper(nn.Module):
    """Flattened-tensor ONNX wrapper keeping float32 I/O and FP16/FP32 internal weights."""

    def __init__(self, base_model, apply_rotary_fn, repeat_kv_fn, use_fp16: bool):
        super().__init__()
        self.core = base_model.model
        self.lm_head = base_model.lm_head
        self.use_fp16 = use_fp16
        self.attns = nn.ModuleList(
            [OnnxAttention(layer.self_attn, apply_rotary_fn, repeat_kv_fn) for layer in self.core.layers]
        )

    def forward(self, input_ids, *past_kv):
        T = input_ids.shape[1]
        past_len = past_kv[0].shape[2]

        cos = self.core.freqs_cos[past_len : past_len + T]
        sin = self.core.freqs_sin[past_len : past_len + T]

        q_pos = torch.arange(T, device=input_ids.device).unsqueeze(1) + past_len
        k_pos = torch.arange(past_len + T, device=input_ids.device).unsqueeze(0)
        causal_mask = torch.where(k_pos > q_pos, -1e9, 0.0).unsqueeze(0).unsqueeze(0)

        hidden_states = self.core.embed_tokens(input_ids)
        presents = []
        for idx, (layer, attn_wrap) in enumerate(zip(self.core.layers, self.attns)):
            pk = past_kv[2 * idx].half() if self.use_fp16 else past_kv[2 * idx]
            pv = past_kv[2 * idx + 1].half() if self.use_fp16 else past_kv[2 * idx + 1]
            residual = hidden_states
            attn_out, nk, nv = attn_wrap(
                layer.input_layernorm(hidden_states), cos, sin, pk, pv, causal_mask
            )
            hidden_states = residual + attn_out
            hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))
            presents.append(nk.float() if self.use_fp16 else nk)
            presents.append(nv.float() if self.use_fp16 else nv)

        hidden_states = self.core.norm(hidden_states)
        logits = self.lm_head(hidden_states[:, -1:, :])
        if self.use_fp16:
            logits = logits.float()
        return (logits, *presents)


def verify_tokenizer_parity(tok_dir: str, out_tok_path: str):
    hf_tok = AutoTokenizer.from_pretrained(tok_dir)
    fast_tok = Tokenizer.from_file(out_tok_path)

    test_convs = [
        [{"role": "user", "content": "你好，请介绍一下你自己，你是谁？"}],
        [
            {"role": "user", "content": "华南理工大学在哪个城市？"},
            {"role": "assistant", "content": "位于广东省广州市。"},
            {"role": "user", "content": "校训是什么？"},
        ],
    ]
    for conv in test_convs:
        hf_prompt = hf_tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        hf_ids = hf_tok(hf_prompt, add_special_tokens=False).input_ids
        manual_prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conv)
        manual_prompt += "<|im_start|>assistant\n"
        fast_ids = fast_tok.encode(manual_prompt, add_special_tokens=False).ids
        assert hf_prompt == manual_prompt
        assert hf_ids == fast_ids
    print("[Verify] Tokenizer & chat_template parity PASSED.", flush=True)


@torch.no_grad()
def verify_onnx_parity(pt_ref, config, onnx_path: str, label: str):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    num_layers = config.num_hidden_layers
    kv_heads = config.num_key_value_heads
    head_dim = config.head_dim

    ids_p = torch.tensor([[1, 128, 520, 1024, 333, 444, 555, 2]], dtype=torch.long)
    pt_out_p = pt_ref(ids_p, use_cache=True)
    pt_logits_p = pt_out_p.logits[:, -1:, :].numpy()

    ort_in_p = {"input_ids": ids_p.numpy()}
    for i in range(num_layers):
        empty = np.zeros((1, kv_heads, 0, head_dim), dtype=np.float32)
        ort_in_p[f"past_k_{i}"] = empty
        ort_in_p[f"past_v_{i}"] = empty
    ort_out_p = sess.run(None, ort_in_p)
    diff_p = float(np.max(np.abs(pt_logits_p - ort_out_p[0])))

    ids_d = torch.tensor([[777]], dtype=torch.long)
    pt_out_d = pt_ref(ids_d, past_key_values=pt_out_p.past_key_values, use_cache=True)
    pt_logits_d = pt_out_d.logits[:, -1:, :].numpy()
    ort_in_d = {"input_ids": ids_d.numpy()}
    for i in range(num_layers):
        ort_in_d[f"past_k_{i}"] = ort_out_p[1 + 2 * i]
        ort_in_d[f"past_v_{i}"] = ort_out_p[2 + 2 * i]
    ort_out_d = sess.run(None, ort_in_d)
    diff_d = float(np.max(np.abs(pt_logits_d - ort_out_d[0])))

    top1_p = int(np.argmax(pt_logits_p)) == int(np.argmax(ort_out_p[0]))
    top1_d = int(np.argmax(pt_logits_d)) == int(np.argmax(ort_out_d[0]))
    print(
        f"[Verify:{label}] prefill diff={diff_p:.3e} (top1={top1_p}) | decode diff={diff_d:.3e} (top1={top1_d})",
        flush=True,
    )


def export_one(mod, cfg_dict: dict, weight_path: str, out_onnx_path: str, use_fp16: bool, opset: int):
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"找不到权重文件: {weight_path}")
    out_parent = os.path.dirname(os.path.abspath(out_onnx_path))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    config = mod.ScutieConfig(**cfg_dict)
    pt_ref = mod.ScutieForCausalLM(config).cpu().eval()
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
    pt_ref.load_state_dict(state_dict, strict=True)

    pt_exp = mod.ScutieForCausalLM(config).cpu().eval()
    pt_exp.load_state_dict(state_dict, strict=True)
    if use_fp16:
        pt_exp.half()

    wrapper = OnnxScutieWrapper(pt_exp, mod.apply_rotary_pos_emb, mod.repeat_kv, use_fp16=use_fp16).eval()

    num_layers = config.num_hidden_layers
    kv_heads = config.num_key_value_heads
    head_dim = config.head_dim

    dummy_ids = torch.tensor([[1, 100, 200, 300]], dtype=torch.long)
    dummy_past = []
    input_names = ["input_ids"]
    output_names = ["logits"]
    dynamic_axes = {"input_ids": {0: "batch", 1: "seq_len"}, "logits": {0: "batch"}}
    for i in range(num_layers):
        dummy_past.extend([
            torch.zeros((1, kv_heads, 2, head_dim), dtype=torch.float32),
            torch.zeros((1, kv_heads, 2, head_dim), dtype=torch.float32),
        ])
        kn, vn = f"past_k_{i}", f"past_v_{i}"
        pkn, pvn = f"present_k_{i}", f"present_v_{i}"
        input_names.extend([kn, vn])
        output_names.extend([pkn, pvn])
        dynamic_axes[kn] = {0: "batch", 2: "past_len"}
        dynamic_axes[vn] = {0: "batch", 2: "past_len"}
        dynamic_axes[pkn] = {0: "batch", 2: "total_len"}
        dynamic_axes[pvn] = {0: "batch", 2: "total_len"}

    print(f"[Export] {weight_path} -> {out_onnx_path} ({'FP16' if use_fp16 else 'FP32'})...", flush=True)
    t0 = time.time()
    torch.onnx.export(
        wrapper,
        (dummy_ids, *dummy_past),
        out_onnx_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(out_onnx_path, load_external_data=True)
    onnx.save_model(onnx_model, out_onnx_path, save_as_external_data=False)
    print(f"[Export] Done in {time.time() - t0:.1f}s | Size: {os.path.getsize(out_onnx_path) / (1024**2):.1f} MB", flush=True)
    verify_onnx_parity(pt_ref, config, out_onnx_path, os.path.basename(out_onnx_path))


def resolve_output_path(output_arg: str | None, weight_path: str, out_dir: str) -> str:
    if not output_arg:
        stem = os.path.splitext(os.path.basename(weight_path))[0]
        return os.path.join(out_dir, f"{stem}.onnx")
    if not output_arg.lower().endswith(".onnx"):
        output_arg = f"{output_arg}.onnx"
    if os.path.isabs(output_arg) or os.path.dirname(output_arg):
        return os.path.abspath(output_arg)
    return os.path.join(out_dir, output_arg)


def main():
    parser = argparse.ArgumentParser(description="Export Scutie PyTorch (.pth) weights to ONNX")
    parser.add_argument(
        "--model_dir", "--v5_dir", dest="model_dir", type=str, default=DEFAULT_MODEL_DIR,
        help="包含 model/model_scutie.py、weight/、model/ 的项目目录（默认: 仓库根目录）",
    )
    parser.add_argument(
        "--weight", type=str, default=None,
        help="自定义 .pth 权重路径（不传则自动导出 weight/scutie_sft_1024.pth 与 weight/scutie_pretrain_1024.pth）",
    )
    parser.add_argument(
        "--output", "--out_name", dest="output", type=str, default=None,
        help="自定义输出 ONNX 文件名或路径（仅搭配 --weight 时有效，如 my_model.onnx 或 D:\\out\\m.onnx）",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="自定义 scutie_config.json 路径（默认自动使用 model/scutie_config.json）",
    )
    parser.add_argument(
        "--tokenizer", type=str, default=None,
        help="自定义 tokenizer 目录或 tokenizer.json 路径（默认使用 model/）",
    )
    parser.add_argument("--out_dir", type=str, default=os.path.join(PACK_DIR, "model"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--fp32", action="store_true", help="Export FP32 instead of FP16")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mod = import_scutie_module(args.model_dir)

    config_candidates = [
        args.config,
        os.path.join(args.model_dir, "model", "scutie_config.json"),
        os.path.join(args.model_dir, "weight", "scutie_config.json"),
    ]
    config_path = next((p for p in config_candidates if p and os.path.isfile(p)), None)
    if config_path:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        shutil.copy2(config_path, os.path.join(args.out_dir, "scutie_config.json"))
    else:
        cfg_dict = {}
    cfg_dict["flash_attn"] = False

    tok_arg = args.tokenizer or os.path.join(args.model_dir, "model")
    tok_json_src = tok_arg if os.path.isfile(tok_arg) else os.path.join(tok_arg, "tokenizer.json")
    tok_dir_src = os.path.dirname(tok_arg) if os.path.isfile(tok_arg) else tok_arg
    out_tok = os.path.join(args.out_dir, "tokenizer.json")
    if os.path.isfile(tok_json_src):
        shutil.copy2(tok_json_src, out_tok)
        if os.path.isfile(os.path.join(tok_dir_src, "tokenizer_config.json")):
            verify_tokenizer_parity(tok_dir_src, out_tok)

    use_fp16 = not args.fp32

    if args.weight:
        weight_path = os.path.abspath(args.weight)
        out_onnx = resolve_output_path(args.output, weight_path, args.out_dir)
        export_one(mod, cfg_dict, weight_path, out_onnx, use_fp16=use_fp16, opset=args.opset)
    else:
        targets = [
            (("scutie_sft_1024.pth", "scutie_sft.pth"), "scutie_sft.onnx"),
            (("scutie_pretrain_1024.pth", "scutie_pretrain.pth"), "scutie_pretrain.onnx"),
        ]
        for pth_candidates, onnx_name in targets:
            pth_path = next(
                (os.path.join(args.model_dir, "weight", n) for n in pth_candidates
                 if os.path.isfile(os.path.join(args.model_dir, "weight", n))),
                None,
            )
            if not pth_path:
                print(f"[Skip] Missing {pth_candidates} in {os.path.join(args.model_dir, 'weight')}", flush=True)
                continue
            export_one(mod, cfg_dict, pth_path, os.path.join(args.out_dir, onnx_name), use_fp16=use_fp16, opset=args.opset)


if __name__ == "__main__":
    main()
