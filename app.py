import os
import streamlit as st
import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
try:
    import ollama as ollama_client
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Configuration
MODEL_PATH = r"D:\NIBM\Computer Vision\CW-2\models\vit_b16_best.pth"
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LLM_MODEL = 'gemma3:4b'   # Ollama model name, adjust if needed (e.g. llama3.2:3b)

# The 38 class names output by the original dataset processing
CLASS_NAMES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]
NUM_CLASSES = len(CLASS_NAMES)

# Agricultural knowledge base corresponding to the classes above
DISEASE_KNOWLEDGE = {
    'Apple___Apple_scab': {
        'plant': 'Apple', 'disease': 'Apple Scab',
        'pathogen': 'Venturia inaequalis (fungus)',
        'severity': 'Moderate',
        'symptoms': 'Olive-green or brown velvety lesions on leaves and fruit',
        'remedy': 'Apply fungicides (captan, mancozeb); prune infected branches; remove fallen leaves',
        'prevention': 'Resistant cultivars; adequate spacing for air circulation',
        'economic_impact': 'High — significant yield and quality loss'
    },
    'Apple___Black_rot': {
        'plant': 'Apple', 'disease': 'Black Rot',
        'pathogen': 'Botryosphaeria obtusa (fungus)',
        'severity': 'High',
        'symptoms': 'Brown lesions with concentric rings; mummified fruit',
        'remedy': 'Remove mummified fruit; apply copper-based fungicides; prune dead wood',
        'prevention': 'Good sanitation; avoid wounding fruit',
        'economic_impact': 'High — fruit becomes unmarketable'
    },
    'Apple___Cedar_apple_rust': {
        'plant': 'Apple', 'disease': 'Cedar Apple Rust',
        'pathogen': 'Gymnosporangium juniperi-virginianae (fungus)',
        'severity': 'Moderate',
        'symptoms': 'Bright orange/yellow spots on leaves; tube-like structures beneath',
        'remedy': 'Fungicide applications (myclobutanil) in spring; remove nearby junipers',
        'prevention': 'Plant resistant apple varieties',
        'economic_impact': 'Moderate — reduces photosynthesis and fruit quality'
    },
    'Apple___healthy': {
        'plant': 'Apple', 'disease': 'None — Healthy',
        'pathogen': 'N/A', 'severity': 'None',
        'symptoms': 'No visible disease symptoms',
        'remedy': 'Maintain current care regimen',
        'prevention': 'Continue routine monitoring and balanced fertilisation',
        'economic_impact': 'None'
    },
    'Tomato___Late_blight': {
        'plant': 'Tomato', 'disease': 'Late Blight',
        'pathogen': 'Phytophthora infestans (oomycete)',
        'severity': 'Critical',
        'symptoms': 'Water-soaked lesions on leaves; white mould on underside; fruit rot',
        'remedy': 'Remove and destroy infected plants; apply chlorothalonil or copper fungicides',
        'prevention': 'Certified disease-free seed; avoid overhead irrigation; crop rotation',
        'economic_impact': 'Catastrophic — can destroy entire crop in days'
    },
    'Tomato___Early_blight': {
        'plant': 'Tomato', 'disease': 'Early Blight',
        'pathogen': 'Alternaria solani (fungus)',
        'severity': 'Moderate',
        'symptoms': 'Dark brown spots with concentric rings (target-board pattern) on older leaves',
        'remedy': 'Remove affected leaves; apply mancozeb or copper fungicide',
        'prevention': 'Mulching; avoid wetting leaves; crop rotation',
        'economic_impact': 'Moderate — reduces yield and plant vigour'
    },
    'Tomato___healthy': {
        'plant': 'Tomato', 'disease': 'None — Healthy',
        'pathogen': 'N/A', 'severity': 'None',
        'symptoms': 'No visible disease symptoms',
        'remedy': 'Maintain current care regimen',
        'prevention': 'Regular scouting; balanced NPK fertilisation',
        'economic_impact': 'None'
    },
    'Potato___Early_blight': {
        'plant': 'Potato', 'disease': 'Early Blight',
        'pathogen': 'Alternaria solani (fungus)',
        'severity': 'Moderate',
        'symptoms': 'Brown target-spot lesions; yellowing of lower leaves',
        'remedy': 'Fungicide (chlorothalonil); remove infected lower leaves; balanced fertilisation',
        'prevention': 'Certified seed potatoes; crop rotation; adequate potassium',
        'economic_impact': 'Moderate — defoliates plants, reduces tuber yield'
    },
    'Potato___Late_blight': {
        'plant': 'Potato', 'disease': 'Late Blight',
        'pathogen': 'Phytophthora infestans (oomycete)',
        'severity': 'Critical',
        'symptoms': 'Dark water-soaked lesions; white mycelia on leaf undersides; tuber rot',
        'remedy': 'Destroy infected plants; metalaxyl or cymoxanil fungicides',
        'prevention': 'Resistant varieties; avoid excess moisture; certified seed',
        'economic_impact': 'Catastrophic — caused the 1840s Irish famine'
    },
    'Grape___Black_rot': {
        'plant': 'Grape', 'disease': 'Black Rot',
        'pathogen': 'Guignardia bidwellii (fungus)',
        'severity': 'High',
        'symptoms': 'Tan lesions with dark borders on leaves; shrivelled black mummified berries',
        'remedy': 'Mancozeb or myclobutanil fungicides; remove mummified clusters',
        'prevention': 'Pruning for airflow; remove infected material; early-season sprays',
        'economic_impact': 'High — can destroy >80% of crop in wet years'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'plant': 'Maize', 'disease': 'Northern Leaf Blight',
        'pathogen': 'Setosphaeria turcica (fungus)',
        'severity': 'Moderate–High',
        'symptoms': 'Long grey-green to tan cigar-shaped lesions on leaves',
        'remedy': 'Fungicide (propiconazole); resistant hybrids',
        'prevention': 'Crop rotation; tillage to bury residue; resistant varieties',
        'economic_impact': 'High — up to 50% yield loss in severe cases'
    }
}


def query_ontology(class_name: str) -> dict:
    for key, info in DISEASE_KNOWLEDGE.items():
        if key.lower() == class_name.lower() or class_name.lower() in key.lower():
            return info
    return {
        'plant': 'Unknown', 'disease': 'Unknown',
        'pathogen': 'Unknown', 'severity': 'Unknown',
        'symptoms': 'No information available',
        'remedy': 'Consult local agricultural extension officer',
        'prevention': 'General good agricultural practice',
        'economic_impact': 'Unknown'
    }


def call_llm(prompt: str) -> str:
    if OLLAMA_AVAILABLE:
        try:
            response = ollama_client.chat(
                model=LLM_MODEL,
                messages=[{'role': 'user', 'content': prompt}]
            )
            return response['message']['content']
        except Exception as e:
            return f"[Error connecting to Ollama: {str(e)}]\nPlease start the Ollama service or check the model name."
    else:
        return (
            "[Fallback Advisory — LLM Unavailable]\n"
            "The detected condition has been cross-referenced with the agricultural ontology. "
            "Please review the remedy and prevention information provided in the structured report below. "
            "For a full natural language advisory, ensure Ollama is installed and running."
        )


def generate_advisory_report(detected_class: str, confidence: float, model_name: str) -> tuple:
    info = query_ontology(detected_class)

    prompt = f"""You are an expert agricultural advisor AI specialising in plant pathology.

A computer vision model ({model_name}) has analysed a leaf image and produced the following detection:
- Detected Class   : {detected_class}
- Disease          : {info['disease']}
- Affected Plant   : {info['plant']}
- Confidence Score : {confidence*100:.1f}%
- Causal Pathogen  : {info['pathogen']}
- Severity Level   : {info['severity']}
- Symptoms         : {info['symptoms']}
- Known Remedy     : {info['remedy']}
- Prevention       : {info['prevention']}
- Economic Impact  : {info['economic_impact']}

Please produce a farmer-friendly advisory report covering:
1. DIAGNOSIS SUMMARY: Plain-English explanation of what was detected and how confident we are.
2. IMMEDIATE ACTIONS: Step-by-step actions the farmer should take within the next 24–72 hours.
3. TREATMENT PLAN: Detailed treatment recommendations (chemical and/or organic options).
4. PREVENTION STRATEGY: Long-term prevention practices to avoid recurrence.
5. ECONOMIC ALERT: Brief note on potential yield or financial impact if untreated.
6. WHEN TO SEEK EXPERT HELP: Specific conditions under which the farmer should contact a local agronomist.

Write in clear, concise language suitable for a farmer with basic literacy. 
Use short paragraphs and numbered lists where appropriate."""

    llm_response = call_llm(prompt)

    structured_data = {
        'Class': detected_class,
        'Disease': info['disease'],
        'Plant': info['plant'],
        'Confidence': f"{confidence*100:.1f}%",
        'Severity': info['severity'],
        'Pathogen': info['pathogen'],
        'Symptoms': info['symptoms'],
        'Remedy': info['remedy'],
        'Prevention': info['prevention'],
        'Economic Impact': info['economic_impact']
    }

    return structured_data, llm_response


@st.cache_resource
def load_model():
    def build_vit(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
        model = timm.create_model(
            'vit_base_patch16_224',
            pretrained=False,
            num_classes=0
        )
        in_features = model.num_features
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )
        class ViTClassifier(nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head
            def forward(self, x):
                x = self.backbone(x)
                x = self.head(x)
                return x
        return ViTClassifier(model, head)

    model = build_vit(NUM_CLASSES, freeze_backbone=True)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    else:
        st.warning(f"Model weights not found at {MODEL_PATH}. It will run with untrained weights (for testing only).")
    model.to(DEVICE)
    model.eval()
    return model


val_test_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


def predict_image(image_pil, model):
    img_np = np.array(image_pil.convert('RGB'))
    augmented = val_test_transform(image=img_np)
    img_tensor = augmented['image'].unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0]
    
    confidence, predicted_idx = torch.max(probs, 0)
    pred_class = CLASS_NAMES[predicted_idx.item()]
    return pred_class, confidence.item()


def main():
    st.set_page_config(page_title="Plant Disease Advisor", layout="wide", page_icon="🌿")
    
    st.title("🌿 Plant Disease Detection & Advisor")
    st.markdown("Upload a leaf image to detect diseases using a Vision Transformer (ViT-B/16) and receive a comprehensive advisory report courtesy of an Agricultural Ontology and Ollama LLM.")
    
    st.sidebar.header("Options")
    st.sidebar.info("This app specifically uses the **ViT-B/16** model for detection.")
    if not OLLAMA_AVAILABLE:
        st.sidebar.error("Ollama client library is not installed. LLM Advisory will use a generic fallback message.")
    
    uploaded_file = st.file_uploader("Upload an image of a plant leaf...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
        with st.spinner("Loading model and analysing image..."):
            model = load_model()
            pred_class, confidence = predict_image(image, model)
            
            with col1:
                st.success(f"**Predicted Class:** {pred_class}")
                st.info(f"**Confidence:** {confidence*100:.2f}%")
        
        with st.spinner("Querying local ontology and generating Ollama report..."):
            structured_data, llm_report = generate_advisory_report(pred_class, confidence, "ViT-B/16")
        
        with col2:
            st.subheader("📊 Ontology-Derived Facts")
            st.json(structured_data, expanded=False)
            
            st.subheader("💡 Expert Advisory Report (Ollama)")
            st.markdown(llm_report)

if __name__ == "__main__":
    main()
