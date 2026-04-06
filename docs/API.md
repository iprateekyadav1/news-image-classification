# Flask REST API Reference

The demo app (`demo/app.py`) exposes a simple REST API for interacting with the trained models programmatically.

**Base URL:** `http://localhost:5000`

---

## GET `/`

Serves the interactive demo HTML page.

**Response:** `text/html` — the Cyberpunk HUD UI.

---

## GET `/status`

Returns the load status of all three models.

**Response:**
```json
{
  "cnn": true,
  "bilstm": true,
  "distilbert": true,
  "classes": {
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    "agnews":  ["World", "Sports", "Business", "Sci/Tech"]
  }
}
```

`cnn`, `bilstm`, `distilbert` are `false` if the corresponding checkpoint was not found at startup.

---

## GET `/sample-image`

Returns a random image from the CIFAR-10 test set (10,000 images).

**Response:**
- Content-Type: `image/jpeg`
- Header `X-True-Label`: the ground-truth class name (e.g. `"cat"`)
- Body: JPEG image bytes (32×32 pixels, RGB)

**Example (Python):**
```python
import requests
r = requests.get("http://localhost:5000/sample-image")
true_label = r.headers["X-True-Label"]
with open("sample.jpg", "wb") as f:
    f.write(r.content)
print(f"True label: {true_label}")
```

**Error responses:**
| Code | Reason |
|------|--------|
| 503 | CIFAR-10 test dataset not available at startup |

---

## POST `/predict/image`

Classifies an image using the CNN model.

**Request:** `multipart/form-data`

| Field | Type | Description |
|-------|------|-------------|
| `image` | file | Any image file (PNG, JPEG, WebP, etc.) |

The image is resized to 32×32 internally. Any resolution is accepted.

**Response:**
```json
{
  "top": {
    "class": "cat",
    "confidence": 84.32
  },
  "all": [
    { "class": "cat",        "confidence": 84.32 },
    { "class": "dog",        "confidence": 9.17  },
    { "class": "frog",       "confidence": 2.44  },
    { "class": "bird",       "confidence": 1.81  },
    { "class": "deer",       "confidence": 1.12  },
    { "class": "horse",      "confidence": 0.52  },
    { "class": "airplane",   "confidence": 0.31  },
    { "class": "ship",       "confidence": 0.18  },
    { "class": "automobile", "confidence": 0.08  },
    { "class": "truck",      "confidence": 0.05  }
  ]
}
```

`all` is sorted by confidence descending. `confidence` values are percentages (0–100), summing to 100.

**Example (Python):**
```python
import requests

with open("my_image.jpg", "rb") as f:
    r = requests.post(
        "http://localhost:5000/predict/image",
        files={"image": f}
    )

data = r.json()
print(f"Predicted: {data['top']['class']} ({data['top']['confidence']:.1f}%)")
```

**Example (curl):**
```bash
curl -X POST http://localhost:5000/predict/image \
  -F "image=@my_image.jpg"
```

**Error responses:**
| Code | Body | Reason |
|------|------|--------|
| 400 | `{"error": "No image file provided"}` | Missing `image` field |
| 400 | `{"error": "Cannot read image: ..."}` | File is not a valid image |
| 503 | `{"error": "CNN model not loaded"}` | Checkpoint not found at startup |

---

## POST `/predict/text`

Classifies a news headline or article using both BiLSTM and DistilBERT simultaneously.

**Request:** `application/json`

```json
{
  "text": "NASA's James Webb Space Telescope captures images of distant galaxies."
}
```

**Response:**
```json
{
  "bilstm": [
    { "class": "Sci/Tech",  "confidence": 75.84 },
    { "class": "World",     "confidence": 12.41 },
    { "class": "Business",  "confidence": 7.33  },
    { "class": "Sports",    "confidence": 4.42  }
  ],
  "distilbert": [
    { "class": "Sci/Tech",  "confidence": 97.21 },
    { "class": "World",     "confidence": 1.83  },
    { "class": "Business",  "confidence": 0.61  },
    { "class": "Sports",    "confidence": 0.35  }
  ],
  "warnings": []
}
```

Results are in dataset order (World, Sports, Business, Sci/Tech), not sorted. `confidence` values are percentages summing to 100 per model.

**Warnings:** The `warnings` array contains zero or more human-readable strings for edge-case inputs:

| Trigger | Warning message |
|---------|----------------|
| Input < 3 tokens | "Input is very short — results may be unreliable." |
| > 30% non-ASCII chars | "Non-English text detected — models were trained on English only." |
| No ASCII alphabetic tokens | "No English words found — please enter a news headline." |
| One token > 50% of all tokens | "Repetitive input detected — confidence scores may be artificially high." |

**Example (Python):**
```python
import requests

r = requests.post(
    "http://localhost:5000/predict/text",
    json={"text": "Federal Reserve raises interest rates as inflation remains high."}
)
data = r.json()

if data.get("warnings"):
    print("Warnings:", data["warnings"])

bilstm_top = max(data["bilstm"], key=lambda x: x["confidence"])
bert_top   = max(data["distilbert"], key=lambda x: x["confidence"])

print(f"BiLSTM:     {bilstm_top['class']} ({bilstm_top['confidence']:.1f}%)")
print(f"DistilBERT: {bert_top['class']} ({bert_top['confidence']:.1f}%)")
```

**Error responses:**
| Code | Body | Reason |
|------|------|--------|
| 400 | `{"error": "Please enter some text before classifying."}` | Empty input |
| 400 | `{"error": "No English words found — ..."}` | No ASCII alphabetic tokens |
| 503 | `{"error": "No text models loaded"}` | Both BiLSTM and DistilBERT unavailable |

When only one text model is loaded, the other's key is `null` in the response:
```json
{
  "bilstm": [...],
  "distilbert": null,
  "warnings": []
}
```

---

## Running Programmatic Benchmarks

```python
import requests, json

headlines = [
    "Manchester City beat Arsenal 3-1 in the Premier League.",
    "Federal Reserve raises interest rates to combat inflation.",
    "NASA's Webb Telescope reveals oldest galaxies ever observed.",
    "UN Security Council meets to address the conflict in Gaza.",
]

for text in headlines:
    r = requests.post("http://localhost:5000/predict/text", json={"text": text})
    d = r.json()
    bilstm  = max(d["bilstm"],     key=lambda x: x["confidence"])
    bert    = max(d["distilbert"], key=lambda x: x["confidence"])
    print(f"\n{text[:60]}")
    print(f"  BiLSTM:     {bilstm['class']:10s} {bilstm['confidence']:.1f}%")
    print(f"  DistilBERT: {bert['class']:10s} {bert['confidence']:.1f}%")
```
