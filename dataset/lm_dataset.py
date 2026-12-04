import os

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(ROOT, "dataset", "packed", "train_main.bin")
DEFAULT_SFT = os.path.join(ROOT, "dataset", "sft", "sft.jsonl")


class PackedPretrainDataset(Dataset):
    def __init__(self, bin_path=DEFAULT_BIN, seq_len=512):
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.n_tokens = os.path.getsize(bin_path) // 2
        self.n_blocks = self.n_tokens // seq_len
        self._mm = None

    @property
    def data(self):
        if self._mm is None:
            self._mm = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._mm

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, i):
        start = i * self.seq_len
        chunk = np.asarray(self.data[start:start + self.seq_len], dtype=np.int64)
        if chunk.size < self.seq_len:
            chunk = np.pad(chunk, (0, self.seq_len - chunk.size), constant_values=0)
        input_ids = torch.from_numpy(chunk)
        return input_ids, input_ids.clone()


class SFTDataset(Dataset):
    def __init__(self, data_path=DEFAULT_SFT, tok=None, max_length=512):
        super().__init__()
        self.tok = tok
        self.max_length = max_length
        self.samples = load_dataset("json", data_files=data_path, split="train")
        self.bos_id = self.tok("<|im_start|>assistant\n", add_special_tokens=False).input_ids
        self.eos_id = self.tok("<|im_end|>", add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        return self.tok.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=False
        )

    def generate_labels(self, input_ids):
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        sample = self.samples[index]
        prompt = self.create_chat_prompt(sample["conversations"])
        input_ids = self.tok(prompt).input_ids[:self.max_length]
        input_ids += [self.tok.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        labels = [t if t != self.tok.pad_token_id else -100 for t in labels]
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
