# Install dependencies if not installed:
# pip install datasets transformers torchaudio soundfile -q

import torch
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# -------------------------------
# 1. Load sample dataset
# -------------------------------
dataset = load_dataset(
    "mozilla-foundation/common_voice_11_0",
    "en",
    split="train[:50]",   # small subset for demo
    trust_remote_code=True  # <-- avoids the custom code error
)

# -------------------------------
# 2. Create fake multi-class labels
# -------------------------------
# For demo: classify sentences based on length
def add_fake_label(example):
    length = len(example["sentence"].split())
    if length < 5:
        example["label"] = 0  # short
    elif length < 10:
        example["label"] = 1  # medium
    else:
        example["label"] = 2  # long
    return example

dataset = dataset.map(add_fake_label)

# -------------------------------
# 3. Preprocessing: audio -> input_values
# -------------------------------
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

def preprocess(batch):
    audio = batch["audio"]
    inputs = processor(audio["array"], sampling_rate=16000, return_tensors="pt", padding=True)
    batch["input_values"] = inputs.input_values[0]
    batch["attention_mask"] = inputs.attention_mask[0]
    batch["labels"] = batch["label"]
    return batch

dataset = dataset.map(preprocess)

# PyTorch dataloader
def collate_fn(batch):
    input_values = torch.stack([item["input_values"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.tensor([item["labels"] for item in batch])
    return {"input_values": input_values, "attention_mask": attention_mask, "labels": labels}

dataloader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

# -------------------------------
# 4. Define Model
# -------------------------------
class SpeechClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.classifier = nn.Linear(self.wav2vec.config.hidden_size, num_classes)

    def forward(self, input_values, attention_mask):
        outputs = self.wav2vec(input_values, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        pooled = hidden_states.mean(dim=1)  # mean pooling
        logits = self.classifier(pooled)
        return logits

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SpeechClassifier(num_classes=3).to(device)

# -------------------------------
# 5. Training loop (2 epochs demo)
# -------------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
criterion = nn.CrossEntropyLoss()

for epoch in range(2):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_values, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")

# -------------------------------
# 6. Test one example
# -------------------------------
model.eval()
test_example = dataset[0]
with torch.no_grad():
    input_values = test_example["input_values"].unsqueeze(0).to(device)
    attention_mask = test_example["attention_mask"].unsqueeze(0).to(device)
    logits = model(input_values, attention_mask)
    pred = torch.argmax(logits, dim=-1).item()

print("\nTranscript:", test_example["sentence"])
print("True Label:", test_example["labels"])
print("Predicted Label:", pred)
