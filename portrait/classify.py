"""Local zero-shot triage. Never infers identity or commercial rights."""

import cv2
import numpy as np
from PIL import ImageOps

from .core import LABELS
from .models import prepare


class PortraitGate:
    """Only detect geometry; no face identity descriptors or ethnicity inference."""

    def __init__(self, model):
        self.detector = cv2.FaceDetectorYN_create(
            str(model), "", (640, 640), 0.60, 0.30, 2000
        )

    def measure(self, image):
        im = ImageOps.contain(image.convert("RGB"), (640, 640))
        w, h = im.size
        pixels = np.zeros((640, 640, 3), np.uint8)
        pixels[:h, :w] = np.asarray(im)[:, :, ::-1]
        faces = self.detector.detect(pixels)[1]
        info = []
        if faces is not None:
            for row in faces:
                x, y, bw, bh = map(int, row[:4])
                area = pixels[max(y, 0) : min(h, y + bh), max(x, 0) : min(w, x + bw)]
                if not area.size or min(area.shape[:2]) < 12:
                    continue
                gray = cv2.cvtColor(cv2.resize(area, (112, 112)), cv2.COLOR_BGR2GRAY)
                info.append(
                    (
                        round(bh / h, 3),
                        round(float(row[-1]), 3),
                        round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 1),
                    )
                )
        info.sort(reverse=True)
        return {
            "faces": info,
            "luma": int(cv2.cvtColor(pixels[:h, :w], cv2.COLOR_BGR2GRAY).mean()),
            "w": image.width,
            "h": image.height,
        }


prompts = [
    "a person holding an object in their hands, a microphone, phone, bag or cup",
    "people at night or in a very dark dimly lit room",
    "a group photograph of several people together",
    "a person partly hidden behind foreground objects, furniture or other people",
    "a person wearing clothes the same color as the background blending into it",
    "a photo of a person under dramatic colorful stage lighting or strong backlighting",
    "a person in an unusual pose bending crouching or leaning sideways",
    "a portrait with detailed wispy hair, glasses or a fancy headdress",
    "a full body action shot of a person dancing running or playing sports",
    "a regular photograph of a fully dressed person",
    "an empty landscape, architecture or still life without people",
    "a cartoon, painting, poster, screenshot or text document",
    "nudity, sexually explicit photo or underwear",
    "graphic violence, blood, injury, fighting or weapons",
    "a presenter demonstrating a product in a livestream or makeup tutorial",
    "a casual close up selfie or everyday lifestyle photo at home",
    "a candid street portrait or people interacting at night",
    "a sports game, concert stage, news conference or distant crowd",
]


def norm(x):
    return x / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def classifier(base):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4

    def session(s):
        return ort.InferenceSession(
            str(base / (s + "_model_quantized.onnx")),
            opts,
            providers=["CPUExecutionProvider"],
        )

    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    seq = tok.encode_batch(prompts)
    n = max(len(s.ids) for s in seq)
    txt = session("text")
    args = {
        "input_ids": np.array(
            [s.ids + [49407] * (n - len(s.ids)) for s in seq], np.int64
        ),
        "attention_mask": np.array(
            [s.attention_mask + [0] * (n - len(s.ids)) for s in seq], np.int64
        ),
    }
    emb = norm(txt.run(None, {i.name: args[i.name] for i in txt.get_inputs()})[0])
    del txt
    vis = session("vision")

    def score(im):
        pix = (
            np.asarray(ImageOps.pad(im, (224, 224), color=(123, 117, 104)), np.float32)
            / 255
        )
        pix = (pix - [0.48145466, 0.4578275, 0.40821073]) / [
            0.26862954,
            0.26130258,
            0.27577711,
        ]
        return (
            norm(
                vis.run(
                    None,
                    {"pixel_values": pix.transpose(2, 0, 1)[None].astype("float32")},
                )[0]
            )
            @ emb.T
        )[0]

    return score


def rank(scores, faces, brightness):
    # These offsets are heuristics, not probabilities.
    weights = scores[: len(LABELS)].copy()
    weights[4] -= 0.026
    if brightness < 80:
        weights[1] += 0.036
    if brightness > 115:
        weights[1] -= 0.04
    if sum(f[0] > 0.08 for f in faces) > 1:
        weights[2] += 0.055
    if faces and faces[0][0] > 0.26:
        weights[7] += 0.014
    return [LABELS[i] for i in np.argsort(-weights)[:3]]


class Classifier:
    def __init__(self, folder):
        folder = prepare(folder)
        self.score = classifier(folder)
        self.gate = PortraitGate(folder / "face.onnx")

    def __call__(self, image):
        info = self.gate.measure(image)
        faces = info["faces"]
        scores = self.score(image)
        best = scores[:10].max()
        flags = []
        if not faces or faces[0][0] < 0.07:
            flags.append("small_or_hidden_face")
        if scores[10:12].max() > best + 0.008:
            flags.append("nonportrait")
        if scores[12:14].max() >= best - 0.012:
            flags.append("sensitive")
        if scores[17] > scores[14:17].max() + 0.01:
            flags.append("off_topic")
        top = rank(scores, faces, info["luma"])
        return {
            "primary": top[0],
            "suggestions": top,
            "flags": flags,
            "face_ratio": faces[0][0] if faces else 0.0,
        }
