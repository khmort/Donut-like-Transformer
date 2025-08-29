import os
import torch
from PIL import Image


def resize_open(path, width, height = -1):
    """
    Opens an image, then resizes it and returns the resulting image.
    """
    img = Image.open(path).convert("RGB")
    ratio_w = width / img.width
    if height == -1:
        ratio_h = ratio_w
    else:
        ratio_h = height / img.height
    img = img.resize((int(ratio_w * img.width), int(ratio_h * img.height)))
    return img

def pad_seq(tokens, length, pad_id = 0):
    return tokens + [pad_id] * (length - len(tokens))

def pad_seqs(tokens_list, pad_id = 0):
    max_length = max([len(tokens) for tokens in tokens_list])
    new_list = []
    for tokens in tokens_list:
        new_list.append(pad_seq(tokens=tokens, length=max_length, pad_id=pad_id))
    return new_list

def generate_square_subsequent_mask(sz: int):
    mask = torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)
    return mask