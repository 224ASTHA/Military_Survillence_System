"""Step 2: classifier (airplane / bird / drone / helicopter). MobileNetV3-small, CPU-friendly."""
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
from Config import *

torch.set_num_threads(max(1, torch.get_num_threads()))
torch.manual_seed(SEED)
SIZE, BATCH, EPOCHS, LR = 160, 32, 8, 1e-3        # small size keeps CPU training fast
dev = "cpu"

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.RandomHorizontalFlip(),
                               transforms.ColorJitter(0.3, 0.3), transforms.RandomRotation(10),
                               transforms.ToTensor(), norm])
tf_eval = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), norm])

ds = {s: datasets.ImageFolder(CLS_DIR / s, tf_train if s == "train" else tf_eval)
      for s in ["train", "val", "test"]}
classes = ds["train"].classes
dl = {s: DataLoader(d, BATCH, shuffle=(s == "train"), num_workers=0) for s, d in ds.items()}

model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))

# Calculating the weights of the class
counts = np.bincount(ds["train"].targets, minlength=len(classes))
weights = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float)
loss_fn = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)


def evaluate(split):
    model.eval(); ys, ps = [], [] # actual class labels (ys), predicted class labels (ps)
    with torch.no_grad():
        for x, y in dl[split]:
            ps += model(x).argmax(1).tolist(); ys += y.tolist() # toList => converts the pyTorch tensors to python list
    return np.array(ys), np.array(ps)


best = 0
for ep in range(EPOCHS):
    model.train(); tot = 0
    for x, y in dl["train"]:
        opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step(); tot += loss.item()
    sched.step()
    y, p = evaluate("val"); acc = (y == p).mean()
    print(f"epoch {ep + 1}/{EPOCHS}  loss {tot / len(dl['train']):.3f}  val acc {acc:.3f}")
    if acc >= best:
        best = acc
        torch.save({"model": model.state_dict(), "classes": classes, "size": SIZE}, "classifier.pt") # we are saving this so that we can use this model later and we don't have to continusly train the model again and again

ckpt = torch.load("classifier.pt"); model.load_state_dict(ckpt["model"])
y, p = evaluate("test")
print("\nTEST RESULTS (videos never seen in training)")
print(classification_report(y, p, target_names=classes, digits=3))
print(confusion_matrix(y, p))