# save_weights.py - one-time: save the DINOv3 ViT-B/16 backbone weights so the demo app loads them from disk
# (no Hugging Face download at every start). Output: /kaggle/working/weights/dinov3_vitb16.pth + weights.json
import os, json, hashlib, time, torch, timm
NAME = "vit_base_patch16_dinov3.lvd1689m"
OUT = os.environ.get("DEMO_WEIGHTS_OUT", "/kaggle/working/weights"); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
m = timm.create_model(NAME, pretrained=os.environ.get("TRAIN_NO_PRETRAINED") is None, num_classes=0).eval()
p = f"{OUT}/dinov3_vitb16.pth"; torch.save(m.state_dict(), p)
h = hashlib.md5(open(p, "rb").read()).hexdigest()
json.dump({"model": NAME, "timm": timm.__version__, "torch": torch.__version__, "md5": h,
           "n_tensors": len(m.state_dict())}, open(f"{OUT}/weights.json", "w"), indent=1)
x = torch.randn(1, 3, 224, 224)
m2 = timm.create_model(NAME, pretrained=False, num_classes=0).eval(); m2.load_state_dict(torch.load(p, map_location="cpu"))
with torch.no_grad():
    d = (m.forward_features(x) - m2.forward_features(x)).abs().max().item()
print(f"saved {p} ({os.path.getsize(p)/2**20:.0f} MB, md5 {h}), reload max|diff| = {d:.2e}, {time.time()-t0:.0f}s")
print("WEIGHTS_OK" if d == 0 else "WEIGHTS_MISMATCH")
