#import libraries
import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

#configure page
st.set_page_config(page_title="Rice Leaf | Disease Detection", layout="wide")
folder = Path(__file__).resolve().parent
st.markdown(f"<style>{(folder / 'style.css').read_text()}</style>", unsafe_allow_html=True)

#load evaluation data
with (folder / "class_names.json").open(encoding="utf-8") as file:
    class_names = json.load(file)
with (folder / "evaluation.json").open(encoding="utf-8") as file:
    evaluation = json.load(file)

matrix = np.array(evaluation["confusion_matrix"])
support = matrix.sum(axis=1)
correct = np.diag(matrix)
precision = correct / matrix.sum(axis=0)
recall = correct / support
f1 = 2 * precision * recall / (precision + recall)
accuracy = correct.sum() / matrix.sum()

#load trained model
@st.cache_resource
def load_model():
    from tensorflow import keras
    return keras.models.load_model(folder / "rice_leaf_cnn.keras", compile=False)

#show project overview
st.markdown('''
<div class="page-heading">
    <div><h1>Rice leaf disease detection</h1>
    <p>Inspect a leaf photo and explore the evidence behind the model.</p></div>
    <div class="model-name">MobileNetV2<span>Transfer learning · 3 classes</span></div>
</div>
''', unsafe_allow_html=True)

st.markdown(f'''
<div class="metric-grid">
    <div class="metric-card"><span>Test accuracy</span><strong>{accuracy:.1%}</strong><small>21 of 24 test images correct</small></div>
    <div class="metric-card"><span>Dataset images</span><strong>119</strong><small>Across 3 disease classes</small></div>
    <div class="metric-card"><span>Macro F1-score</span><strong>{f1.mean():.3f}</strong><small>Equal weight for each class</small></div>
    <div class="metric-card"><span>Validation accuracy</span><strong>95.83%</strong><small>23 of 24 images at epoch 23</small></div>
</div>
''', unsafe_allow_html=True)
st.caption("Metrics are from the saved notebook evaluation for this bundled model.")
analysis_tab, dataset_tab, evaluation_tab = st.tabs(["Leaf analysis", "Dataset overview", "Model evaluation"])

#analyze a leaf image
with analysis_tab:
    upload_column, result_column = st.columns([1.05, 1], gap="large")
    with upload_column:
        with st.container(border=True):
            st.subheader("Choose a leaf image")
            source = st.radio("Image source", ["Upload photo", "Dataset example"], horizontal=True)
            photo_bytes = None
            if source == "Upload photo":
                uploaded_photo = st.file_uploader("JPG or PNG · up to 15 MB", type=["jpg", "jpeg", "png"])
                if uploaded_photo is not None:
                    photo_bytes = uploaded_photo.getvalue()
                    image_name = uploaded_photo.name
            else:
                example_label = st.selectbox("Example disease", class_names)
                image_name = evaluation["examples"][class_names.index(example_label)]
                photo_bytes = (folder / "assets" / image_name).read_bytes()
                st.caption(f"Dataset label · {example_label}. This example belongs to the test set.")

            photo = None
            image_id = None
            if photo_bytes is not None:
                image_id = hashlib.sha256(photo_bytes).hexdigest()
                try:
                    with Image.open(io.BytesIO(photo_bytes)) as image:
                        photo = ImageOps.exif_transpose(image).convert("RGB")
                    st.image(photo, width="stretch")
                    st.caption(f"{image_name} · {photo.width} × {photo.height} pixels")
                except (OSError, ValueError, Image.DecompressionBombError):
                    st.error("This image could not be opened. Choose a readable JPG or PNG photo.")
            else:
                st.markdown('<div class="photo-guide">Use a sharp photo with the leaf clearly visible.<br>Include the affected area in the frame.</div>', unsafe_allow_html=True)

            if st.session_state.get("image_id") != image_id:
                st.session_state["image_id"] = image_id
                st.session_state.pop("prediction", None)
            predict = st.button("Analyze leaf", type="primary", disabled=photo is None, width="stretch")

    with result_column:
        with st.container(border=True):
            st.subheader("Analysis result")
            if predict and photo is not None:
                try:
                    with st.spinner("Analyzing image..."):
                        model_image = ImageOps.pad(photo, (224, 224))
                        model_input = np.expand_dims(np.asarray(model_image), axis=0)
                        scores = load_model().predict(model_input, verbose=0)[0]
                    st.session_state["prediction"] = scores.tolist()
                except Exception as error:
                    st.session_state.pop("prediction", None)
                    st.error("Prediction could not run in this Python environment.")
                    with st.expander("View error details"):
                        st.code(str(error), language="text")

            prediction = st.session_state.get("prediction")
            if prediction is not None:
                predicted_id = int(np.argmax(prediction))
                st.markdown(f'''<div class="prediction-box"><span>Predicted disease</span>
                    <h2>{html.escape(class_names[predicted_id])}</h2>
                    <strong>{prediction[predicted_id]:.1%}</strong><small>Model score for this image</small></div>''', unsafe_allow_html=True)
                for label, score in zip(class_names, prediction):
                    st.markdown(f'''<div class="score-row"><span>{html.escape(label)}</span><b>{score:.1%}</b></div>
                    <div class="score-track"><div style="width:{score * 100:.2f}%"></div></div>''', unsafe_allow_html=True)
                st.caption("Scores express the model's preference among the three classes. A high score can accompany an incorrect prediction.")
            else:
                st.markdown('''<div class="empty-result"><h3>Your result appears here</h3>
                    <p>Upload a photo or select a dataset example, then choose <b>Analyze leaf</b>.</p></div>''', unsafe_allow_html=True)
            st.markdown('''<div class="scope-note"><b>Supported inputs</b><br>
                Rice leaves affected by bacterial leaf blight, brown spot, or leaf smut.
                Healthy leaves and other diseases are outside the training classes.</div>''', unsafe_allow_html=True)

    with st.expander("How this prediction is produced"):
        st.write("The photo is corrected for camera orientation, converted to RGB and padded to 224 × 224 pixels. Scaling to −1 through 1 happens inside the saved model. MobileNetV2 extracts image features and the trained output layer assigns scores to the three classes.")

#show dataset analysis
with dataset_tab:
    st.subheader("119 images, three disease classes")
    st.write("PRCP-1001 RiceLeaf contains 40 bacterial leaf blight, 40 brown spot and 39 leaf smut images.")
    distribution_column, split_column = st.columns(2, gap="large")
    with distribution_column:
        with st.container(border=True):
            st.markdown("#### Class distribution")
            fig = go.Figure(go.Bar(
                x=evaluation["class_counts"], y=class_names, orientation="h",
                marker_color=["#176b52", "#65a38b", "#c4a568"],
                text=evaluation["class_counts"], textposition="outside",
                hovertemplate="%{y}<br>%{x} images<extra></extra>"
            ))
            fig.update_layout(height=280, margin=dict(l=0,r=25,t=10,b=15),
                              xaxis=dict(range=[0,47],title="Images",dtick=10),
                              yaxis=dict(autorange="reversed"), showlegend=False,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
    with split_column:
        with st.container(border=True):
            st.markdown("#### Training and evaluation split")
            split_data = pd.DataFrame({"Split":list(evaluation["split_counts"]),
                                       "Images":list(evaluation["split_counts"].values())})
            split_data["Share"] = split_data["Images"].map(lambda count:f"{count / 119:.1%}")
            st.dataframe(split_data, hide_index=True, width="stretch")
            st.write("Training learns the output layer. Validation selects the best epoch. Test images measure the selected model's performance.")
            st.caption("Stratified split · random seed 42 · augmentation applied during training")

    st.markdown("#### Dataset checks")
    checks = pd.DataFrame({"Check":["Unreadable images","Exact pixel duplicates","Image width","Image height"],
                           "Result":["0","0","250–3,081 px","71–900 px"]})
    st.dataframe(checks, hide_index=True, width="stretch")
    st.caption("The project brief lists 120 images and mentions leaf blast. The supplied ZIP contains 119 images and uses the label Leaf smut.")
    st.markdown("#### Example leaves")
    for column, label, filename in zip(st.columns(3), class_names, evaluation["examples"]):
        with column:
            with st.container(border=True):
                st.image(str(folder / "assets" / filename), width="stretch")
                st.markdown(f"**{label}**")
                st.caption("Example from the test set")

#show model evaluation
with evaluation_tab:
    st.subheader("Performance on 24 test images")
    st.write("The saved model correctly classified 21 images. All three errors involved Leaf smut.")
    matrix_column, recall_column = st.columns([1.2,1], gap="large")
    with matrix_column:
        with st.container(border=True):
            st.markdown("#### Confusion matrix")
            fig = go.Figure(go.Heatmap(
                z=matrix, x=class_names, y=class_names, text=matrix,
                texttemplate="%{text}", textfont=dict(size=20), zmin=0,zmax=8,
                colorscale=[[0,"#eef4f0"],[1,"#155c49"]], showscale=False,
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Images: %{z}<extra></extra>"
            ))
            fig.update_layout(height=340, margin=dict(l=0,r=0,t=5,b=10),
                              xaxis=dict(title="Predicted disease",tickangle=-15),
                              yaxis=dict(title="Actual disease",autorange="reversed"),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
    with recall_column:
        with st.container(border=True):
            st.markdown("#### Correctly identified by class")
            for label, hits, total in zip(class_names, correct, support):
                st.markdown(f"**{label}**")
                st.progress(float(hits / total), text=f"{hits} of {total} images · {hits / total:.1%} recall")
            st.caption("Two Leaf smut images were predicted as bacterial leaf blight, and one as brown spot.")

    report = pd.DataFrame({"Disease":class_names,"Precision":precision,"Recall":recall,"F1-score":f1,"Test images":support})
    st.dataframe(report,hide_index=True,width="stretch",column_config={
        "Precision":st.column_config.NumberColumn(format="%.3f"),
        "Recall":st.column_config.NumberColumn(format="%.3f"),
        "F1-score":st.column_config.NumberColumn(format="%.3f")
    })
    st.download_button("Download evaluation table",report.to_csv(index=False),"rice_leaf_evaluation.csv","text/csv")
    with st.expander("Training setup and evaluation limits", expanded=True):
        st.write("MobileNetV2 with ImageNet weights and a frozen feature extractor. Global average pooling, 20% dropout and a three-class softmax output. Training used Adam, a learning rate of 0.001, batches of 8 and a maximum of 25 epochs. Early stopping restored the weights with the lowest validation loss.")
        st.write("This is a small, single-split evaluation. One changed test prediction moves accuracy by 4.17 percentage points. Near-duplicate leaves and farm-level independence were not verified. Performance on new farms, healthy leaves and other diseases remains unmeasured.")

st.caption("Rice Leaf · PRCP-1001 · Academic image classification project")
