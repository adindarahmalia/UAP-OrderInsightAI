
import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier

# 1. Periksa GPU
print("CUDA Available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

# 2. Buat data sintetis
np.random.seed(42)

X_train = np.random.randn(800, 12).astype(np.float32)
y_train = np.random.randint(0, 2, 800).astype(np.int64)

# 3. Inisialisasi TabNet pada GPU
model = TabNetClassifier(
    device_name="cuda",
    verbose=1
)

# 4. Jalankan training sederhana
model.fit(
    X_train=X_train,
    y_train=y_train,
    max_epochs=5,
    patience=5,
    batch_size=256,
    virtual_batch_size=128,
    num_workers=0
)

# 5. Uji prediksi
predictions = model.predict(X_train[:5])

print("Prediksi:", predictions)
print("TabNet device:", model.device)
print("TABNET GPU TEST: BERHASIL")
