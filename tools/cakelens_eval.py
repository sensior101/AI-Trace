"""CakeLens v5(MIT, fangpenlin/cakelens-v5) 비교: torchcodec 대신 cv2로 프레임을 읽는다(같은 RGB uint8 [N,3,H,W]).

준비: uv pip install --no-deps --target $AITRACE_DATA/tools/cakelens cakelens-v5==0.1.2  (프로젝트 torch 버전을 바꾸지 않게 따로 설치)
    uv run python tools/cakelens_eval.py test reports/results/cake_scores.csv   # 최신 시험 세트 → ml.compare_modern summary가 합친다
    uv run python tools/cakelens_eval.py cases 영상::이름 ...                   # 1초 구간별 점수
"""
import csv, os, sys, types
from pathlib import Path
import cv2, numpy as np, torch

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AITRACE_DATA", REPO.parent / "ai-trace-data"))
sys.path.insert(0, str(DATA / "tools" / "cakelens"))
sys.path.insert(0, str(REPO))



class CvDecoder:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.metadata = types.SimpleNamespace(num_frames=n)
        self.pos = 0

    def __getitem__(self, sl):
        if sl.start != self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, sl.start); self.pos = sl.start
        out = []
        for _ in range(sl.stop - sl.start):
            ok, f = self.cap.read()
            if not ok:
                break
            self.pos += 1
            out.append(torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
        if not out:
            h, w = int(self.cap.get(4)), int(self.cap.get(3))
            return torch.zeros((1, 3, h, w), dtype=torch.uint8)
        return torch.stack(out)


tc = types.ModuleType("torchcodec"); tcd = types.ModuleType("torchcodec.decoders"); tcd.VideoDecoder = CvDecoder
sys.modules["torchcodec"] = tc; sys.modules["torchcodec.decoders"] = tcd
from cakelens import constants  # noqa: E402
from cakelens.datasets import read_frames  # noqa: E402
from cakelens.model import Model, make_transformer  # noqa: E402

model = Model(); model.load_from_huggingface_hub(); model = model.eval().cuda()
tf = make_transformer()


@torch.no_grad()
def score_video(path, bs=1):
    dec = CvDecoder(path)
    n = dec.metadata.num_frames
    times, probs, batch, bt = [], [], [], []
    for idx in range(0, max(1, (n + 8) // 9)):
        if idx * 9 >= n and idx > 0:
            break
        batch.append(tf(read_frames(dec, idx))); bt.append((idx * 9 + 4.5) / dec.fps)
        if len(batch) == bs:
            probs += model(torch.stack(batch).cuda()).sigmoid()[:, 0].tolist(); times += bt; batch, bt = [], []
    if batch:
        probs += model(torch.stack(batch).cuda()).sigmoid()[:, 0].tolist(); times += bt
    return np.array(times), np.array(probs)


mode = sys.argv[1]
if mode == "test":
    from ml.principles2 import groups_modern
    from data.modern_sources import test_raw_names
    TEST = test_raw_names()
    rows = []
    vids = [(g, l, p) for g, l, ps in groups_modern() for p in ps if p.name in TEST and g not in ("ai_wan21", "real_phone")]
    for k, (g, l, p) in enumerate(vids):
        try:
            t, pr = score_video(p)
            rows.append({"group": g, "label": l, "video": p.name, "cake_mean": float(pr.mean() * 100)})
        except Exception as e:
            print("skip", p.name, e, flush=True)
        if k % 50 == 0:
            print(k, len(vids), flush=True)
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
else:  # 초별
    for spec in sys.argv[2:]:
        p, name = spec.rsplit("::", 1)
        t, pr = score_video(p)
        n = int(np.ceil(t.max() + 0.5)) if len(t) else 0
        sec = [float(pr[(t >= s) & (t < s + 1)].mean() * 100) if ((t >= s) & (t < s + 1)).any() else float("nan") for s in range(n)]
        print(name, "평균 %.1f" % (pr.mean() * 100), " ".join("%.0f" % x for x in sec), flush=True)
