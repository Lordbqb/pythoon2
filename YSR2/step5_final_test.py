# -*- coding: utf-8 -*-
"""
УСР, вариант 1. ШАГ 5: ФИНАЛЬНАЯ оценка на тестовой выборке.
Выбранная модель: PyTorch, эксперимент B (P_B_regularized_best.pt).
Выбор сделан по валидации.
"""

# %% Ячейка 1. Импорты и загрузка выбранной модели
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import config as cfg
import torch_common as tc

assert not cfg.QUICK_TEST, "Поставьте QUICK_TEST = False в config.py и перезапустите ядро"
TAG = "P_B_regularized"
tc.set_seed(cfg.SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = tc.MiniXception(dropout_rate=0.5).to(device)
model.load_state_dict(torch.load(cfg.MODEL_DIR / f"{TAG}_best.pt", map_location=device))
model.eval()
print("Модель загружена:", cfg.MODEL_DIR / f"{TAG}_best.pt")

# %% Ячейка 2. Загрузка теста и предсказания
x_test, y_test, files_test = tc.load_split("test")
print("test:", x_test.shape, "| Cat:", int((y_test == 0).sum()), "| Dog:", int((y_test == 1).sum()))

logits = []
with torch.no_grad():
    for i in range(0, len(x_test), cfg.BATCH_SIZE):
        xb = torch.from_numpy(x_test[i:i + cfg.BATCH_SIZE]).to(device).float() / 255.0
        logits.append(model(xb).cpu().numpy())
logits = np.concatenate(logits)
prob_dog = 1 / (1 + np.exp(-logits))          # вероятность класса Dog
y_pred = (logits > 0).astype(int)             # порог 0.5

# %% Ячейка 3. Метрики
def metrics_from(y_true, y_hat):
    tp = int(((y_true == 1) & (y_hat == 1)).sum())    # собака, угадана собака
    tn = int(((y_true == 0) & (y_hat == 0)).sum())    # кошка, угадана кошка
    fp = int(((y_true == 0) & (y_hat == 1)).sum())    # кошка, названа собакой
    fn = int(((y_true == 1) & (y_hat == 0)).sum())    # собака, названа кошкой
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": acc, "precision_Dog": prec, "recall_Dog": rec, "f1_Dog": f1,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}

m = metrics_from(y_test, y_pred)
print(pd.Series(m).round(4).to_string())
print("Положительный класс = Dog (1). Для Cat precision и recall меняются местами по смыслу.")
with open(cfg.OUT_DIR / f"test_metrics_{TAG}.json", "w", encoding="utf-8") as f:
    json.dump(m, f, indent=2)
pd.DataFrame({"file": files_test, "true": y_test, "pred": y_pred, "prob_dog": prob_dog}
             ).to_csv(cfg.OUT_DIR / f"test_predictions_{TAG}.csv", index=False)

# %% Ячейка 4. Матрица ошибок
cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Cat", "Dog"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Cat", "Dog"])
ax.set_xlabel("Предсказано"); ax.set_ylabel("Истина")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
ax.set_title("Матрица ошибок, test")
fig.tight_layout()
fig.savefig(cfg.OUT_DIR / f"confusion_matrix_{TAG}.png", dpi=150)
plt.show()

# %% Ячейка 5. Примеры верных и ошибочных предсказаний
def show(indices, title, fname):
    n = min(len(indices), 8)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for a in axes.ravel():
        a.axis("off")
    for a, k in zip(axes.ravel(), indices[:n]):
        a.imshow(x_test[k].transpose(1, 2, 0))
        a.set_title(f"истина {tc.CLASS_NAMES[y_test[k]]}\nпредск. {tc.CLASS_NAMES[y_pred[k]]} "
                    f"(P(Dog)={prob_dog[k]:.2f})", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(cfg.OUT_DIR / fname, dpi=150)
    plt.show()

conf = np.abs(prob_dog - 0.5)                          # уверенность модели
wrong = np.where(y_pred != y_test)[0]
right = np.where(y_pred == y_test)[0]
wrong = wrong[np.argsort(-conf[wrong])]                # сначала самые уверенные ошибки
rng = np.random.default_rng(cfg.SEED)
right_sample = rng.permutation(right)[:8]              # случайные верные, не отобранные «красивые»
show(right_sample, "Верные предсказания (случайные)", f"examples_correct_{TAG}.png")
show(wrong, "Ошибки (самые уверенные первыми)", f"examples_errors_{TAG}.png")
print("Всего ошибок:", len(wrong), "из", len(y_test))