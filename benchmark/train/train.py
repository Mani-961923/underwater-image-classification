import argparse, glob, json, math, os, random, time, zipfile
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

# ---------------- settings for one run ----------------
ENHANCED = ["mlle", "semiuir", "ssuie", "cclnet", "ushape"]          # step-5 enhancers (D20 B5); images from Kaggle zips
p = argparse.ArgumentParser()
p.add_argument("--dataset", default="aqua20", choices=["aqua20", "f4k", "plankton"])
p.add_argument("--split", default="subset", choices=["subset", "subset_random"])  # subset_random = leaky random split (F4K)
p.add_argument("--model", required=True, choices=["resnet18", "resnet50", "densenet121", "vit", "convnext", "eva02", "dinov3_lora"])
p.add_argument("--variant", default="orig", choices=["orig", "clahe"] + ENHANCED)        # which images
p.add_argument("--recipe", default="btech", choices=["btech", "improved"])    # how to train
p.add_argument("--loss", default="ce", choices=["ce", "wce", "focal"])
p.add_argument("--sampler", default="none", choices=["none", "weighted"])
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--patience", type=int, default=6)       # early stopping on val macro-F1
p.add_argument("--bs", type=int, default=32)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--smoke", action="store_true")          # tiny quick run to test the code
p.add_argument("--out", default="/kaggle/working/runs")
p.add_argument("--eval_only", action="store_true")      # no training: load an existing run's best.pt, save TTA logits
p.add_argument("--drop_ckpt", action="store_true")      # delete best.pt at the end (logits are kept): output-size limit
# D24 EIA-LoRA pilot: train on raw + enhanced versions, evaluate on RAW (primary) and on every pool version (secondary)
p.add_argument("--mode", default="single", choices=["single", "enhaug", "eia"])   # enhaug: random version per sample (CE);
p.add_argument("--pool", nargs="+", default=["clahe", "mlle", "semiuir", "ssuie", "cclnet"])  # eia: raw + 2 distinct enhanced views
p.add_argument("--js_lambda", type=float, default=12.0)  # AugMix (Hendrycks et al. 2020) default, not tuned (D24)
p.add_argument("--accum", type=int, default=1)          # gradient accumulation (only if 3 views x bs do not fit in memory)
p.add_argument("--no_jitter", action="store_true")   # D28 ablation: improved recipe without colour jitter
args = p.parse_args()
if args.mode != "single":
    assert args.variant == "orig", "--mode enhaug/eia train on raw + pool versions; leave --variant at orig"
    assert all(v in ["clahe"] + ENHANCED for v in args.pool) and len(set(args.pool)) >= 2, "--pool needs >= 2 enhanced versions"
IN = os.environ.get("TRAIN_INPUT_ROOT", "/kaggle/input")              # overridable for local tests only
TMP = os.environ.get("TRAIN_TMP_ROOT", "/kaggle/tmp")
PRETRAINED = os.environ.get("TRAIN_NO_PRETRAINED") is None            # local tests: no weight downloads

prefix = "" if args.dataset == "aqua20" else f"{args.dataset}_"
suffix = ("_rsplit" if args.split == "subset_random" else "") + ("_nojit" if args.no_jitter else "")
RUN_VARIANT = args.variant if args.mode == "single" else args.mode
name = prefix + f"{args.model}_{RUN_VARIANT}_{args.recipe}_{args.loss}_{args.sampler}_s{args.seed}" + suffix + ("_smoke" if args.smoke else "")
base_name = name
if args.eval_only:
    name = base_name + "_ttaeval"
out = os.path.join(args.out, name)
os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/metrics.json") and not args.smoke:
    print("Already finished, skipping:", name); raise SystemExit(0)

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.benchmark = True
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = dev.type == "cuda"

# ---------------- data ----------------
def enhanced_root(variant, ds):
    """Unpack the 256-px enhanced images of one dataset once per session (from the enhancer's output zips) and
    return the folder; file paths inside mirror path_orig ('<ds>_256/orig/<id>.jpg'). Safe with two runs at once."""
    root = os.path.join(TMP, "enh", variant); done = os.path.join(root, f".done_{ds}"); lock = done + ".lock"
    if os.path.exists(done):
        return root
    os.makedirs(root, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL); os.close(fd); mine = True
    except FileExistsError:
        mine = False
    if not mine:                                      # the other GPU's run is unpacking: wait for it
        while not os.path.exists(done):
            assert os.path.exists(lock) or os.path.exists(done), f"unpacking {variant} failed in the other run"
            time.sleep(5)
        return root
    try:
        return _unpack(variant, ds, root, done)
    finally:
        if os.path.exists(lock):
            os.remove(lock)                           # a failed unpack must not leave other runs waiting

def _unpack(variant, ds, root, done):
    pat = f"{variant}_outputs_{ds}.zip" if variant == "mlle" else f"{variant}_outputs_part*.zip"
    zps = sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
    key, n = f"{ds}_256/", 0
    if not zps:   # Kaggle DATASETS unpack uploaded zips into folders: copy '<...>{variant}_outputs<...>/<ds>_256/' instead
        dirs = sorted(d for d in glob.glob(f"{IN}/**/{ds}_256", recursive=True)
                      if os.path.isdir(d) and f"{variant}_outputs" in d)
        assert dirs, f"{pat} (or an unpacked '{variant}_outputs' folder) not found - attach the {variant} enhancement outputs with 'Add Input'"
        import shutil
        for d in dirs:
            for src in glob.glob(f"{d}/**/*", recursive=True):
                if src.lower().endswith(".jpg"):
                    dst = os.path.join(root, key, os.path.relpath(src, d)); os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(src, dst); n += 1
        print(f"Copied {n} {variant} images of {ds} from {len(dirs)} unpacked folder(s) -> {root}", flush=True)
        open(done, "w").write(str(n))
        return root
    for zp in zps:
        with zipfile.ZipFile(zp) as z:
            for m in z.namelist():
                if m.lower().endswith(".jpg") and key in m:
                    rel = m[m.index(key):]
                    dst = os.path.join(root, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst, "wb") as f:
                        f.write(z.read(m))
                    n += 1
    print(f"Unpacked {n} {variant} images of {ds} from {len(zps)} zip(s) -> {root}", flush=True)
    open(done, "w").write(str(n))
    return root

found = glob.glob(f"{IN}/**/{args.dataset}_data.csv", recursive=True)
assert found, f"{args.dataset}_data.csv not found - attach that dataset's prep notebook with 'Add Input'"
base = os.path.dirname(found[0])
keep = {"label", "class", "test_leak", "path_orig", "path_clahe", args.split}
df = pd.read_csv(found[0], usecols=lambda c: c in keep)
df["subset"] = df[args.split]
if args.variant in ENHANCED:
    df["path"] = enhanced_root(args.variant, args.dataset) + "/" + df["path_orig"]
    miss = int((~df["path"].map(os.path.exists)).sum())
    assert miss == 0, f"{miss} {args.variant} images missing for {args.dataset}"
else:
    df["path"] = base + "/" + df[f"path_{args.variant}"]
VERS = ["orig"] + (args.pool if args.mode != "single" else [])        # versions used for training (multi-view modes)
for v in VERS:
    if v in ENHANCED:
        df[f"vpath_{v}"] = enhanced_root(v, args.dataset) + "/" + df["path_orig"]
        miss = int((~df[f"vpath_{v}"].map(os.path.exists)).sum())
        assert miss == 0, f"{miss} {v} images missing for {args.dataset}"
    else:
        df[f"vpath_{v}"] = base + "/" + df[f"path_{v}"]
NUM = int(df["label"].max()) + 1
class_names = df.drop_duplicates("label").sort_values("label")["class"].tolist()
tr, va, te = [df[df["subset"] == s].reset_index(drop=True) for s in ("train", "val", "test")]
if args.smoke:
    tr, va, te = tr.sample(min(256, len(tr)), random_state=0), va.sample(min(96, len(va)), random_state=0), te.sample(min(96, len(te)), random_state=0)
    args.epochs = min(args.epochs, 2)
counts = np.maximum(np.bincount(df.loc[df["subset"] == "train", "label"], minlength=NUM), 1)

# ---------------- model ----------------
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
BACKBONE = ""
class LoRALinear(nn.Module):
    """D21: frozen linear layer + trainable low-rank update, W' = W + (alpha/r) B A (Hu et al. 2022)."""
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base, self.scale, self.drop = base, alpha / r, nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # B = 0: training starts from the pretrained model
    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

def build_model():
    global BACKBONE
    if args.model == "dinov3_lora":                 # D21 A: DINOv3 ViT-B/16, LoRA r16 a32 d0.05 on attn qkv + proj
        import timm, timm.data
        BACKBONE = "vit_base_patch16_dinov3.lvd1689m"
        m = timm.create_model(BACKBONE, pretrained=PRETRAINED and not args.eval_only, num_classes=NUM)
        for prm in m.parameters():
            prm.requires_grad = False
        n_lora = 0
        for mn, mod in list(m.named_modules()):
            if mn.endswith("attn"):
                for child in ("qkv", "proj"):
                    if isinstance(getattr(mod, child, None), nn.Linear):
                        setattr(mod, child, LoRALinear(getattr(mod, child))); n_lora += 1
        for prm in m.get_classifier().parameters():
            prm.requires_grad = True
        print(f"Backbone: {BACKBONE} + LoRA on {n_lora} layers, trainable "
              f"{sum(q.numel() for q in m.parameters() if q.requires_grad)/1e6:.2f} M", flush=True)
        cfg = timm.data.resolve_model_data_config(m)
        return m, (tuple(cfg["mean"]), tuple(cfg["std"]))
    if args.model in ("vit", "convnext", "eva02") and not (args.model == "vit" and args.recipe == "btech"):
        import timm, timm.data
        if args.model == "vit":
            BACKBONE = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
            m = timm.create_model(BACKBONE, pretrained=PRETRAINED and not args.eval_only, num_classes=NUM)
        elif args.model == "convnext":
            BACKBONE = "convnext_small.fb_in22k_ft_in1k"
            m = timm.create_model(BACKBONE, pretrained=PRETRAINED and not args.eval_only, num_classes=NUM, drop_path_rate=0.1)
        else:
            try:     # EVA-02 fine-tuned on IN-22k -> IN-1k at 448 px, position embeddings resized to 224 px
                BACKBONE = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"
                m = timm.create_model(BACKBONE, pretrained=PRETRAINED and not args.eval_only, num_classes=NUM, img_size=224, drop_path_rate=0.1)
            except Exception as e:
                print("EVA-02 448 fine-tuned weights could not be loaded at 224 px:", repr(e)[:300])
                BACKBONE = "eva02_base_patch14_224.mim_in22k"
                m = timm.create_model(BACKBONE, pretrained=PRETRAINED and not args.eval_only, num_classes=NUM, drop_path_rate=0.1)
        print("Backbone:", BACKBONE, flush=True)
        cfg = timm.data.resolve_model_data_config(m)
        return m, (tuple(cfg["mean"]), tuple(cfg["std"]))
    if args.model == "vit":                                        # B.Tech recipe: torchvision ViT-B/16 (ImageNet-1k)
        BACKBONE = "torchvision vit_b_16 IMAGENET1K_V1"
        m = models.vit_b_16(weights=None if (args.eval_only or not PRETRAINED) else "IMAGENET1K_V1")
        m.heads.head = nn.Linear(m.heads.head.in_features, NUM)
        return m, IMNET
    w = "IMAGENET1K_V1" if args.recipe == "btech" else "DEFAULT"
    BACKBONE = f"torchvision {args.model} {w}"
    m = getattr(models, args.model)(weights=None if (args.eval_only or not PRETRAINED) else w)
    if args.model.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, NUM)
    else:
        m.classifier = nn.Linear(m.classifier.in_features, NUM)
    return m, IMNET

model, (MEAN, STD) = build_model()
model = model.to(dev)

# ---------------- transforms ----------------
if args.recipe == "btech":      # as described in the B.Tech report
    train_tf = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomRotation(15),
                          T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
else:                           # improved recipe: stronger augmentation
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomRotation(15)]
                         + ([] if args.no_jitter else [T.ColorJitter(0.2, 0.2, 0.2, 0.02)])
                         + [T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.25)])
eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

class ImageDS(Dataset):
    def __init__(self, d, tf):
        self.paths, self.labels, self.tf = d["path"].tolist(), d["label"].tolist(), tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, self.labels[i]

class MultiViewDS(Dataset):
    """D24. enhaug: one version drawn uniformly from raw + pool per sample. eia: (raw, enhanced a, enhanced b), a != b,
    each view with its own random augmentation (as in AugMix). Draws use torch RNG (seeded per worker by the DataLoader)."""
    def __init__(self, d, tf, mode, pool):
        self.v = {k: d[f"vpath_{k}"].tolist() for k in ["orig"] + pool}
        self.labels, self.tf, self.mode, self.pool = d["label"].tolist(), tf, mode, pool
    def __len__(self):
        return len(self.labels)
    def _load(self, k, i):
        with Image.open(self.v[k][i]) as im:
            return self.tf(im.convert("RGB"))
    def __getitem__(self, i):
        if self.mode == "enhaug":
            k = (["orig"] + self.pool)[int(torch.randint(len(self.pool) + 1, (1,)))]
            return self._load(k, i), self.labels[i]
        a, b = torch.randperm(len(self.pool))[:2].tolist()
        return (self._load("orig", i), self._load(self.pool[a], i), self._load(self.pool[b], i)), self.labels[i]

def js_consistency(l_raw, l_a, l_b):
    """AugMix Jensen-Shannon consistency term (Hendrycks et al. 2020, official implementation)."""
    p0, pa, pb = F.softmax(l_raw.float(), 1), F.softmax(l_a.float(), 1), F.softmax(l_b.float(), 1)
    log_m = torch.clamp((p0 + pa + pb) / 3.0, 1e-7, 1).log()
    return (F.kl_div(log_m, p0, reduction="batchmean") + F.kl_div(log_m, pa, reduction="batchmean")
            + F.kl_div(log_m, pb, reduction="batchmean")) / 3.0

g = torch.Generator(); g.manual_seed(args.seed)
sampler = None
if args.sampler == "weighted":   # rare classes get drawn more often
    w = 1.0 / counts[tr["label"].values]
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True, generator=g)
lkw = dict(num_workers=args.workers, pin_memory=use_amp, persistent_workers=args.workers > 0)
train_ds = ImageDS(tr, train_tf) if args.mode == "single" else MultiViewDS(tr, train_tf, args.mode, args.pool)
train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=sampler is None, sampler=sampler,
                      drop_last=True, generator=g, **lkw)
val_dl = DataLoader(ImageDS(va, eval_tf), batch_size=64, shuffle=False, **lkw)
test_dl = DataLoader(ImageDS(te, eval_tf), batch_size=64, shuffle=False, **lkw)

# ---------------- loss ----------------
smooth = 0.1 if args.recipe == "improved" else 0.0
class_w = torch.tensor(counts.sum() / (NUM * counts), dtype=torch.float32, device=dev)
def loss_fn(logits, y):
    logits = logits.float()
    if args.loss == "ce":
        return F.cross_entropy(logits, y, label_smoothing=smooth)
    if args.loss == "wce":
        return F.cross_entropy(logits, y, weight=class_w, label_smoothing=smooth)
    ce = F.cross_entropy(logits, y, reduction="none")        # focal loss, gamma = 2
    pt = torch.exp(-ce)
    return ((1 - pt) ** 2 * ce).mean()

# ---------------- optimiser + LR schedule ----------------
is_vit = args.model in ("vit", "eva02")
steps = args.epochs * math.ceil(len(train_dl) / args.accum)       # optimizer steps
if args.recipe == "btech":
    opt = torch.optim.Adam(model.parameters(), lr=3e-5 if is_vit else 1e-4)
    sched = None
else:
    lr = 5e-5 if is_vit else (1e-4 if args.model in ("convnext", "dinov3_lora") else 3e-4)   # dinov3_lora: D21 lr 1e-4
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.05)
    warm = min(2 * math.ceil(len(train_dl) / args.accum), steps // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# ---------------- helpers ----------------
@torch.no_grad()
def predict(dl, tta=False):
    model.eval(); outs = []
    for x, _ in dl:
        x = x.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            z = model(x).float()
            if tta:                                    # test-time augmentation: average with the mirror image
                z = (z + model(torch.flip(x, dims=[3])).float()) / 2
        outs.append(z.cpu())
    return torch.cat(outs).numpy()

def scores(y, logits):
    pred = logits.argmax(1)
    P, R, F1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    per = f1_score(y, pred, labels=list(range(NUM)), average=None, zero_division=0)
    order = np.argsort(counts)                       # rarest classes first (by train count)
    return {"acc": float(accuracy_score(y, pred)), "macro_p": float(P), "macro_r": float(R), "macro_f1": float(F1),
            "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "bottom5_f1": float(per[order[:5]].mean()), "top5_f1": float(per[order[-5:]].mean()),
            "per_class_f1": {class_names[k]: float(per[k]) for k in range(NUM)}}

# ---------------- training loop (with resume + early stopping) ----------------
start_ep, best_f1, bad, hist = 0, -1.0, 0, []
if os.path.exists(f"{out}/last.pt"):
    ck = torch.load(f"{out}/last.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
    if sched: sched.load_state_dict(ck["sched"])
    start_ep, best_f1, bad, hist = ck["epoch"] + 1, ck["best_f1"], ck["bad"], ck["hist"]
    print(f"Resumed from epoch {start_ep}")

if args.eval_only:
    src = sorted(glob.glob(f"/kaggle/working/runs/{base_name}/best.pt") +
                 glob.glob(f"{IN}/**/runs/{base_name}/best.pt", recursive=True))
    assert src, f"best.pt for {base_name} not found (attach the notebook that trained it)"
    model.load_state_dict(torch.load(src[0], map_location=dev, weights_only=True))
    torch.save(model.state_dict(), f"{out}/best.pt")
    args.epochs = 0                                    # skip the training loop
    print("Eval-only from", src[0], flush=True)

print(f"RUN {name} | train {len(tr)} val {len(va)} test {len(te)} | device {dev}", flush=True)
for ep in range(start_ep, args.epochs):
    model.train(); t0 = time.time(); tot, n = 0.0, 0
    opt.zero_grad(set_to_none=True)
    for it, (x, y) in enumerate(train_dl):
        y = y.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            if args.mode == "eia":                     # one forward pass over raw + 2 enhanced views
                xs = torch.cat([v.to(dev, non_blocking=True) for v in x])
                l0, la, lb = model(xs).split(len(y))
                loss = loss_fn(l0, y) + args.js_lambda * js_consistency(l0, la, lb)   # CE on raw only (as AugMix)
            else:
                loss = loss_fn(model(x.to(dev, non_blocking=True)), y)
        scaler.scale(loss / args.accum).backward()
        if (it + 1) % args.accum == 0 or it + 1 == len(train_dl):
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if sched: sched.step()
        tot += loss.item() * len(y); n += len(y)
    ep_time = time.time() - t0
    v = scores(va["label"].values, predict(val_dl))
    hist.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "val_acc": v["acc"], "val_macro_f1": v["macro_f1"], "epoch_sec": ep_time})
    improved = v["macro_f1"] > best_f1
    if improved:
        best_f1, bad = v["macro_f1"], 0
        torch.save(model.state_dict(), f"{out}/best.pt")
    else:
        bad += 1
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "sched": sched.state_dict() if sched else None, "epoch": ep, "best_f1": best_f1, "bad": bad, "hist": hist},
               f"{out}/last.pt")
    print(f"ep {ep+1:2d} | loss {tot/max(n,1):.4f} | val acc {v['acc']:.4f} | val macroF1 {v['macro_f1']:.4f}"
          f"{' *best*' if improved else ''} | {ep_time:.0f}s", flush=True)
    if bad >= args.patience:
        print("Early stopping."); break

# ---------------- final evaluation with the best checkpoint ----------------
model.load_state_dict(torch.load(f"{out}/best.pt", map_location=dev, weights_only=True))
val_logits = predict(val_dl)
t0 = time.time(); test_logits = predict(test_dl); infer_ms = 1000 * (time.time() - t0) / len(te)
val_tta, test_tta = predict(val_dl, tta=True), predict(test_dl, tta=True)
np.save(f"{out}/val_logits_tta.npy", val_tta); np.save(f"{out}/test_logits_tta.npy", test_tta)
yt, clean = te["label"].values, ~te["test_leak"].astype(bool).values
np.save(f"{out}/val_logits.npy", val_logits); np.save(f"{out}/test_logits.npy", test_logits)
np.save(f"{out}/val_labels.npy", va["label"].values); np.save(f"{out}/test_labels.npy", yt)
np.save(f"{out}/test_clean_mask.npy", clean)
pd.DataFrame(hist).to_csv(f"{out}/history.csv", index=False)
extra = {}
if args.mode != "single":                            # D24 secondary: same model evaluated on each enhanced test version
    for v in args.pool:
        dl_v = DataLoader(ImageDS(te.assign(path=te[f"vpath_{v}"]), eval_tf), batch_size=64, shuffle=False, **lkw)
        lg = predict(dl_v); np.save(f"{out}/test_logits_on_{v}.npy", lg)
        extra[f"test_on_{v}"] = scores(yt, lg); extra[f"test_clean_on_{v}"] = scores(yt[clean], lg[clean])
res = {"run": name, **vars(args), "backbone": BACKBONE, "epochs_trained": len(hist), "best_val_macro_f1": best_f1,
       "mean_epoch_sec": float(np.mean([h["epoch_sec"] for h in hist])) if hist else 0.0, "infer_ms_per_img": infer_ms,
       "val": scores(va["label"].values, val_logits), "test": scores(yt, test_logits),
       "test_clean": scores(yt[clean], test_logits[clean]),
       "val_tta": scores(va["label"].values, val_tta), "test_tta": scores(yt, test_tta),
       "test_clean_tta": scores(yt[clean], test_tta[clean]), **extra}
res["variant"] = RUN_VARIANT                          # 'enhaug' / 'eia' for D24 runs (keeps them apart from raw runs)
json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
if os.path.exists(f"{out}/last.pt"):
    os.remove(f"{out}/last.pt")      # free disk; best.pt is kept
if args.eval_only or args.drop_ckpt:
    os.remove(f"{out}/best.pt")      # eval_only: the original run already stores it; drop_ckpt: keep outputs small
t = res["test"]
print(f"DONE {name} | test acc {t['acc']:.4f} | macroF1 {t['macro_f1']:.4f} | bottom5 F1 {t['bottom5_f1']:.4f} "
      f"| clean-test acc {res['test_clean']['acc']:.4f} | TTA acc {res['test_tta']['acc']:.4f} macroF1 {res['test_tta']['macro_f1']:.4f}", flush=True)
