import pandas as pd, torch, numpy as np
from torch.utils.data import Dataset
from typing import Optional
from transformers import AutoTokenizer, AutoModel

class PersonaDataset(Dataset):
    def __init__(self, parquet_path: str, text_encoder: str, min_seconds: float=2.0):
        self.df = pd.read_parquet(parquet_path)
        # basic filter (optionally check duration if available)
        self.df = self.df.reset_index(drop=True)
        self.tokenizer = AutoTokenizer.from_pretrained(text_encoder)
        self.text_model = AutoModel.from_pretrained(text_encoder)
        self.text_model.eval()
        for p in self.text_model.parameters():
            p.requires_grad = False

    def _encode_text(self, txt: str):
        tok = self.tokenizer(txt, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            out = self.text_model(**tok)
            # mean-pool last hidden state
            h = out.last_hidden_state.mean(dim=1)
        return h.squeeze(0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Use provided text_prompt if exists, else synthesize neutral descriptor
        persona = row.get("text_prompt", None) or "neutral timbre, neutral speed, standard accent"
        text_vec = self._encode_text(persona)         # [text_dim]
        spk_vec = torch.tensor(np.asarray(row["embedding"]), dtype=torch.float32) # [spk_dim]
        return text_vec, spk_vec
