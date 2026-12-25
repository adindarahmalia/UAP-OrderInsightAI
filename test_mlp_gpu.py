
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Periksa GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 2. Buat data sintetis
X = torch.randn(1000, 12, device=device)
y = torch.randint(0, 2, (1000,), device=device)

# 3. Buat model MLP sederhana
model = nn.Sequential(
    nn.Linear(12, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
).to(device)

# 4. Siapkan loss dan optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Jalankan training sederhana
model.train()

for epoch in range(5):
    optimizer.zero_grad()

    output = model(X)
    loss = criterion(output, y)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1}/5 - Loss: {loss.item():.4f}")

# 6. Verifikasi lokasi model
print("Model device:", next(model.parameters()).device)
print("GPU:", torch.cuda.get_device_name(0))
print("MLP GPU TEST: BERHASIL")
