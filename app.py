import io,json,time,threading
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import streamlit as st
from ai_edge_litert.interpreter import Interpreter

st.set_page_config(page_title="SegVision AI",page_icon="🔬",layout="wide")
ROOT=Path(__file__).parent
st.title("SegVision AI")
st.caption("U-Net · Binary semantic segmentation · Computer Vision Lab 4")
st.info("Educational demonstration only. Liver masks are not clinical interpretations or diagnoses.")
task=st.sidebar.radio("Segmentation model",["Pedestrian","Liver ultrasound"])
key="pedestrian" if task=="Pedestrian" else "liver"
threshold=st.sidebar.slider("Probability threshold",0.05,0.95,0.50,0.05)
st.sidebar.write("128 × 128 input · U-Net · TensorFlow/Keras training")
@st.cache_resource
def load_model(key):
    model=ROOT/"models"/(key+".tflite")
    interpreter=Interpreter(model_path=str(model),num_threads=2)
    interpreter.allocate_tensors()
    return interpreter,threading.Lock()
def scores(y,p):
    y=y>0; p=p>0
    tp=np.count_nonzero(y&p); fp=np.count_nonzero(~y&p); fn=np.count_nonzero(y&~p)
    return 2*tp/max(1,2*tp+fp+fn),tp/max(1,tp+fp+fn),np.mean(y==p)
def png(im):
    b=io.BytesIO(); im.save(b,format="PNG");return b.getvalue()
folder=ROOT/"samples"/key
examples=sorted(p for p in folder.glob("test_*.png") if not p.stem.endswith("_mask"))
mode=st.radio("Image source",["Built-in test images","Upload image"],horizontal=True)
truth=None
if mode=="Built-in test images":
    if not examples: st.error("Sample images not found."); st.stop()
    chosen=st.selectbox("Sample",examples,format_func=lambda p:p.stem)
    im=Image.open(chosen).convert("RGB")
    truth=np.array(Image.open(chosen.with_name(chosen.stem+"_mask.png")).convert("L").resize((128,128),Image.Resampling.NEAREST))>127
else:
    uploaded=st.file_uploader("Upload an image",type=["png","jpg","jpeg","webp"])
    if uploaded is None: st.stop()
    try: im=ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    except Exception: st.error("Invalid image."); st.stop()
    gt=st.file_uploader("Optional ground-truth binary mask (for evaluation)",type=["png","jpg","jpeg"])
    if gt: truth=np.array(Image.open(gt).convert("L").resize((128,128),Image.Resampling.NEAREST))>127
x=np.asarray(im.resize((128,128),Image.Resampling.BILINEAR),dtype=np.float32)/255
if not (ROOT/"models"/(key+".tflite")).exists():
    st.error("Trained model missing. Upload the generated deployment bundle."); st.stop()
interpreter,lock=load_model(key)
with lock:
    t=time.perf_counter()
    inp=interpreter.get_input_details()[0]; out=interpreter.get_output_details()[0]
    interpreter.set_tensor(inp["index"],x[None].astype(inp["dtype"]))
    interpreter.invoke(); prob=interpreter.get_tensor(out["index"])[0,...,0].copy()
    elapsed=(time.perf_counter()-t)*1000
pred=prob>=threshold; mask=Image.fromarray((pred*255).astype("uint8"))
base=im.resize((128,128),Image.Resampling.BILINEAR)
a=np.asarray(base).copy(); a[pred]=(a[pred]*.5+np.array([0,220,140])*.5).astype("uint8")
overlay=Image.fromarray(a)
st.subheader("Segmentation result")
cols=st.columns(3 if truth is not None else 2)
cols[0].image(im,caption="Original image",use_container_width=True)
if truth is not None: cols[1].image((truth*255).astype("uint8"),caption="Ground-truth mask",use_container_width=True)
cols[-1].image(mask,caption="Predicted binary mask",use_container_width=True)
a,b=st.columns(2); a.image(overlay,caption="Prediction overlay",use_container_width=True);b.image(prob,caption="Foreground probability map",clamp=True,use_container_width=True)
m=st.columns(2);m[0].metric("Foreground pixels",f"{pred.mean():.1%}");m[1].metric("CPU inference",f"{elapsed:.1f} ms")
if truth is not None:
    d,j,acc=scores(truth,pred); m=st.columns(3)
    for col,name,val in zip(m,["Dice","IoU","Pixel accuracy"],[d,j,acc]): col.metric(name,f"{val:.2%}")
st.download_button("Download binary mask",png(mask),"segmentation_mask.png","image/png",type="primary")
st.download_button("Download overlay",png(overlay),"segmentation_overlay.png","image/png")
with st.expander("Held-out test metrics and training history",expanded=True):
    data=json.loads((ROOT/"results"/(key+"_metrics.json")).read_text())
    measured=data["tflite_test"]; m=st.columns(3)
    for col,name,k in zip(m,["Dice","IoU","Pixel accuracy"],["dice","iou","pixel_accuracy"]): col.metric(name,f"{measured[k]:.2%}")
    st.caption(f"Exported model; {data['test_images']} independent test images, at fixed threshold 0.5. Input/model threshold above affects only the displayed sample.")
    st.image(str(ROOT/"results"/(key+"_history.png")),caption="Training and validation curves")
    st.image(str(ROOT/"results"/(key+"_predictions.png")),caption="Five held-out comparisons (Keras checkpoint)")
st.caption("Data sources: Penn-Fudan Pedestrian Database; Xu et al. (2022), Annotated Ultrasound Liver images, DOI 10.5281/zenodo.7272660, via Kaggle orvile. Masks and images resized for educational visualization.")
