"""
Synthetic Counting and Linebreaking Dataset
===========================================

Generates sequences of "words" to mimic a text constraint problem.
The model must predict a newline `\n` at strictly `W` characters. 
"""

import random
import string
import os
import torch
from torch.utils.data import Dataset, DataLoader

# Character vocabulary: [lowercase letters, space, newline, padding]
VOCAB = list(string.ascii_lowercase) + [' ', '\n', '<PAD>']
CHAR_TO_IDX = {c: i for i, c in enumerate(VOCAB)}
IDX_TO_CHAR = {i: c for i, c in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

def generate_fixed_width_document(num_lines: int, width: int = 40) -> str:
    """Generate generic words. A newline strictly occurs at `width` characters."""
    doc = ""
    for _ in range(num_lines):
        line = ""
        while len(line) < width:
            word_len = random.randint(2, 6)
            word = "".join(random.choice(string.ascii_lowercase) for _ in range(word_len))
            if len(line) + len(word) + 1 <= width:
                line += word + " "
            elif len(line) + len(word) == width:
                line += word
            else:
                # Pad out the end
                line += " " * (width - len(line))
        doc += line + "\n"
    return doc

class CountingDataset(Dataset):
    def __init__(self, doc_string: str, seq_len: int = 130):
        # seq_len is harmonic! (13 * 10)
        self.seq_len = seq_len
        self.char_indices = [CHAR_TO_IDX[c] for c in doc_string]
        
    def __len__(self):
        return len(self.char_indices) - self.seq_len
    
    def __getitem__(self, idx):
        x = self.char_indices[idx : idx + self.seq_len]
        y = self.char_indices[idx + 1 : idx + self.seq_len + 1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def get_dataloaders(batch_size=130, width=40, train_lines=1000, val_lines=200):
    train_doc = generate_fixed_width_document(train_lines, width)
    val_doc = generate_fixed_width_document(val_lines, width)
    
    train_ds = CountingDataset(train_doc)
    val_ds = CountingDataset(val_doc)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

if __name__ == "__main__":
    # Smoke test
    doc = generate_fixed_width_document(2, 40)
    print("Example doc:")
    print("0123456789" * 4 + "0")
    print(doc)
    print(f"Vocab size: {VOCAB_SIZE}")
    print("Testing loader...")
    tr, va = get_dataloaders(batch_size=8)
    for x, y in tr:
        print(f"X shape: {x.shape}, Y shape: {y.shape}")
        break
