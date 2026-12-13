"""
Streamlit UI for trying out the fine-tuned model locally.

Run with:
    streamlit run app.py

Expects a folder (default: ./final_model) containing model.safetensors,
config.json, tokenizer.json, generation_config.json.
"""
import os

import streamlit as st
import torch
from tokenizers import decoders
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

st.set_page_config(page_title="PyCoder", page_icon="🐍", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model(model_path: str):
    # Loaded explicitly rather than via AutoTokenizer: this repo only ships
    # tokenizer.json (no tokenizer_config.json), and AutoTokenizer's class
    # resolution can silently leave eos/pad/bos unresolved without it. Naming
    # the special tokens here matches exactly what train_tokenizer.py set.
    tok = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(model_path, "tokenizer.json"),
        bos_token="<|bos|>", eos_token="<|eos|>", pad_token="<|pad|>",
    )

    # Fix a missing ByteLevel decoder if the tokenizer.json was saved without
    # one -- without this, generated text comes back as raw Ġ/Ċ subword
    # tokens instead of real spaces and newlines.
    if tok.backend_tokenizer.decoder is None:
        tok.backend_tokenizer.decoder = decoders.ByteLevel()

    # No explicit dtype kwarg: transformers versions disagree on whether
    # it's called torch_dtype or dtype, and config.json already says
    # float32, which is the default anyway.
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.eval()
    return model, tok


def sanity_check(model):
    """Rough check for an essentially-untrained export: RMSNorm weights
    should have moved well off their init value of 1.0, and linear-layer
    std should have drifted past the init value (commonly 0.02). Returns
    None for the spread/std if the architecture doesn't match the expected
    Llama-style layout, rather than crashing the app."""
    try:
        layer0 = model.model.layers[0]
        ln = layer0.input_layernorm.weight
        q = layer0.self_attn.q_proj.weight
        ln_spread = (ln.max() - ln.min()).item()
        q_std = q.std().item()
        looks_untrained = ln_spread < 0.02 and abs(q_std - 0.02) < 0.005
        return looks_untrained, ln_spread, q_std
    except (AttributeError, IndexError):
        return None, None, None


st.title("🐍 PyCoder — local model tester")

with st.sidebar:
    st.header("Model")
    model_path = st.text_input("Model folder", value="final_model")
    load_clicked = st.button("Load / reload model", use_container_width=True)

    st.header("Generation settings")
    max_new_tokens = st.slider("Max new tokens", 10, 512, 150, step=10)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, step=0.05)
    top_k = st.slider("Top-k", 0, 200, 40, step=5)
    top_p = st.slider("Top-p (nucleus)", 0.1, 1.0, 0.95, step=0.05)
    do_sample = st.checkbox("Sample (uncheck for greedy decoding)", value=True)

if "model" not in st.session_state or load_clicked:
    try:
        st.session_state.model, st.session_state.tok = load_model(model_path)
        st.session_state.model_path = model_path
    except Exception as e:
        st.error(f"Couldn't load model from '{model_path}': {e}")
        st.stop()

model, tok = st.session_state.model, st.session_state.tok

untrained, ln_spread, q_std = sanity_check(model)
if untrained is None:
    st.caption(f"Loaded from `{st.session_state.model_path}` · "
               f"(architecture doesn't match the expected Llama-style layout, "
               f"skipping the untrained-weights check)")
elif untrained:
    st.warning(
        f"⚠️ These weights look close to initialization (layernorm spread={ln_spread:.4f}, "
        f"q_proj std={q_std:.4f}) -- this may be an export of an untrained checkpoint rather "
        f"than your trained one. Output below may be near-random.",
        icon="⚠️",
    )
else:
    st.caption(f"Loaded from `{st.session_state.model_path}` · "
               f"layernorm spread={ln_spread:.4f} · q_proj std={q_std:.4f} "
               f"(moved past init -- looks trained)")

prompt = st.text_area("Prompt", height=150, value="def fibonacci(n):\n    ")
generate_clicked = st.button("Generate", type="primary")

if generate_clicked:
    with st.spinner("Generating..."):
        ids = tok(prompt, return_tensors="pt").input_ids
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=tok.pad_token_id,
        )
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_k=top_k, top_p=top_p)
        with torch.no_grad():
            out = model.generate(ids, **gen_kwargs)
        text = tok.decode(out[0], skip_special_tokens=True)

    st.subheader("Output")
    st.code(text, language="python")
