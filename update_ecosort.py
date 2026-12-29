from pathlib import Path
import shutil
import json
import joblib
import numpy as np
import onnxruntime as ort

base = Path(__file__).resolve().parent
new = base / 'improved'
app = base / 'app.py'
for name in ['mobilenetv2.onnx','best_model.pkl','feature_scaler.pkl','label_encoder.pkl','model_info.json','waste_information.json']:
    if not (new / name).is_file():
        raise FileNotFoundError(new / name)
model = joblib.load(new / 'best_model.pkl')
scaler = joblib.load(new / 'feature_scaler.pkl')
encoder = joblib.load(new / 'label_encoder.pkl')
session = ort.InferenceSession(str(new / 'mobilenetv2.onnx'), providers=['CPUExecutionProvider'])
f = session.run(None, {session.get_inputs()[0].name: np.zeros((1,224,224,3), dtype=np.float32)})[0]
assert f.shape == (1,1280) and scaler.n_features_in_ == 1280
print('Smoke test:', encoder.inverse_transform(model.predict(scaler.transform(f))))
backup = base / 'app_original.py'
if not backup.exists():
    shutil.copy2(app, backup)
s = backup.read_text(encoding='utf-8-sig')
old = 'from image_processing import (\n    preprocess_image,\n    extract_combined_features\n)'
assert old in s, 'Original app import not found; no changes made.'
s = s.replace(old, '''import onnxruntime as ort

@st.cache_resource
def get_feature_session():
    return ort.InferenceSession(
        str(BASE / "improved" / "mobilenetv2.onnx"),
        providers=["CPUExecutionProvider"]
    )

def preprocess_image(path):
    with Image.open(path) as img:
        img = img.convert("RGB").resize((224, 224), Image.Resampling.NEAREST)
        return np.asarray(img, dtype=np.float32) / 127.5 - 1.0

def extract_combined_features(image):
    session = get_feature_session()
    return session.run(None, {
        session.get_inputs()[0].name: image[None, ...]
    })[0].reshape(-1)
''')
for name in ['best_model.pkl','feature_scaler.pkl','label_encoder.pkl','model_info.json','waste_information.json']:
    s = s.replace(f'BASE / "{name}"', f'BASE / "improved" / "{name}"')
s = s.replace('"RGB Histogram",\n            "HOG",\n            "LBP"','"MobileNetV2 (pretrained)"').replace('96, 1764, 10','1280')
s = s.replace('- RGB Color Histograms\n    - Histogram of Oriented Gradients (HOG)\n    - Local Binary Patterns (LBP)', '- MobileNetV2 pretrained feature extractor (1280 features)\n    - Original baseline: RGB, HOG and LBP')
s = s.replace('evaluation = BASE / "evaluation"','''st.subheader("Improved Model Test Results")
    a, b, c = st.columns(3)
    a.metric("Test Accuracy", f"{model_info['test_accuracy']:.2%}")
    b.metric("Test Macro F1", f"{model_info['test_macro_f1']:.4f}")
    c.metric("External Accuracy (9 images)", f"{model_info['external_accuracy']:.2%}")
    st.warning("External testing remains weak. This is an academic prototype, not a reliable disposal decision system.")
    evaluation = BASE / "evaluation"''')
s = s.replace('KNN vs SVM Test Results','Original Baseline: KNN vs SVM Test Results').replace('Controlled Feature Experiments','Original Baseline: Controlled Feature Experiments').replace('st.subheader("External Image Testing")','st.subheader("Original Baseline External Image Testing")')
compile(s, str(app), 'exec')
app.write_text(s, encoding='utf-8')
print('Website updated. Original saved as app_original.py')
