import os
import numpy
import torch
import torch.nn as nn
from tokenizer import DocxTokenizer
import utils as U


# Config
device = torch.device("cpu")
images_folder = "data/images"
xmls_folder = "data/contents"

# Reading and saving XML files to `xmls` list
xmls = []
for xml_name in os.listdir(xmls_folder):
    with open(f'{xmls_folder}/{xml_name}', 'r') as f:
        # NOTE: I used [0:300] to run a faster demo.
        # xmls.append(''.join(f.readlines()))
        xmls.append(''.join(f.readlines())[:300])

# Extract all tokens from all XML strings
docxTokenizer = DocxTokenizer()
for xml in xmls:
    docxTokenizer.make_dictionary(xml)

# Reading image files and storing PIL.Image object in `images` list
images = []
for img_name in os.listdir(images_folder):
    images.append(U.resize_open(
        path=f"{images_folder}/{img_name}",
        width=128.0,
        height=181.0
    ))

# Convert XML strings to tokens
for i in range(len(xmls)):
    xmls[i] = docxTokenizer.tokenize(xmls[i])

# Padding tokens & convert to tensor
xmls = U.pad_seqs(xmls)
xmls = torch.tensor(xmls, dtype=torch.int64, device=device)

# Convert PIL.Image objects to numpy array then torch.Tensor
for idx, img in enumerate(images):
    images[idx] = numpy.array(img, dtype=numpy.float32)
images = torch.tensor(numpy.array(images), device=device)

# images.shape = (batch_size, width, height, channels) to (batch_size, channels, width, height)
images = images.permute(0, 3, 1, 2) / 255.0

# The variable shifted_xmls contains the left-shifted value of the XML tokens.
# The model must learn to convert the combination of the unshifted and encoded input value into the shifted value.
shifted_xmls = torch.zeros_like(xmls)
shifted_xmls[:, :-1] = xmls[:, 1:]


class Converter(nn.Module):
    def __init__(self, d_model, xml_vocab_sz, xml_max_length):

        super().__init__()

        self.d_model = d_model

        # Embedding layer for XMLs
        self.embedding_layer = nn.Embedding(xml_vocab_sz, self.d_model)

        # CNN for images
        self.cnn_seq = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.after_cnn_linear = nn.Linear(64, d_model)

        # Transformer
        self.transformer = nn.Transformer(
            d_model=self.d_model,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        # Target mask
        self.tgt_mask = U.generate_square_subsequent_mask(xml_max_length)

        self.after_transformer_linear = nn.Linear(d_model, xml_vocab_sz)


    def forward(self, images, xmls):
        x = self.cnn_seq(images)                                   # x.shape = (B, channels=64, w, h)
        x = x.reshape(x.size(0), x.size(2) * x.size(3), x.size(1)) # x.shape = (B, w*h, channels)
        x = self.after_cnn_linear(x)                               # x.shape = (B, w*h, d_model)
        y = self.embedding_layer(xmls)                             # y.shape = (B, mxl, d_model)
        result = self.transformer(x, y, tgt_mask=self.tgt_mask)    # result.shape = (B, mxl, d_model)
        result = self.after_transformer_linear(result)             # result.shape = (B, mxl, xml_vocab_size)
        return result

    
    def predict(self, images):
        start_token = docxTokenizer.get_index("<sos>")
        batch_size = images.size(0)
        result = torch.tensor([start_token] + [0] * (self.xml_max_size - 1), device=device).unsqueeze(0).repeat(batch_size, 1)
        pointer = 0
        while pointer < self.xml_max_size:
            output = self.forward(images, result)
            output = torch.argmax(output, dim=2)
            result[:, pointer + 1] = output[:, pointer]
            self._print_chunk(output, pointer)
            pointer += 1
        return result
    
    def _print_chunk(self, output, pointer):
        for item in output[:, pointer]:
            print(f"`{docxTokenizer.get_word(item.item())}`   id={item.item()}")


model = Converter(
    d_model=128,
    xml_vocab_sz=len(docxTokenizer.word_to_idx),
    xml_max_length=xmls.size(1)
)
model.to(device)
loss_fn = nn.CrossEntropyLoss()
optim = torch.optim.Adam(params=model.parameters())
epochs = 500

for e in range(epochs):
    optim.zero_grad()
    logits = model(images, xmls)
    logits = logits.view(-1, logits.size(-1))
    target = shifted_xmls.view(-1)
    loss = loss_fn(logits, target)
    loss.backward()
    optim.step()
    print(f"Epoch: {e + 1}, Loss: {loss.item()}")

# Test model
# model.predict(images[0:1])
print("\n** Test model **")
model_res = model(images[0:1], xmls[0:1])
args = torch.argmax(model_res, dim=2)
print("tokens:")
print(args[0])
print("\n==============")
print(  "| prediction |")
print(  "==============")
print(docxTokenizer.detokenize([item.item() for item in args[0]]))
print("\n==============")
print(  "|    Truth   |")
print(  "==============")
print(docxTokenizer.detokenize([item.item() for item in shifted_xmls[0]]))