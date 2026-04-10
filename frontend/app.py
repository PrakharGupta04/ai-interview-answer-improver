"""
Streamlit Frontend: AI Interview Answer Improver
Run from project root: streamlit run frontend/app.py
"""

import copy
import gc
import html as html_lib
import json
import os
import subprocess
import sys

import altair as alt
import pandas as pd
import streamlit as st
import torch
from transformers import T5ForConditionalGeneration

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

EVAL_SCRIPT = os.path.join(BASE_DIR, "evaluation", "evaluate.py")
EVAL_JSON = os.path.join(BASE_DIR, "evaluation", "eval_results.json")
EVAL_BUNDLED_JSON = os.path.join(BASE_DIR, "evaluation", "eval_results_bundled.json")

from interview_inference import (
    BASE_MODEL_NAME,
    FINETUNED_PATH,
    generate_improved_answer,
    load_tokenizer,
    load_tokenizer_for_t5_checkpoint,
)

st.set_page_config(
    page_title="AI Interview Answer Improver",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }
  .main > div { padding-top: 1rem; }
  .hero {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 40%, #0c1929 100%);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 16px;
    padding: 2.2rem 2.5rem 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
  }
  .hero h1 { color: #f1f5f9; font-size: 1.75rem; font-weight: 800; margin: 0 0 0.4rem 0; }
  .hero p { color: #64748b; font-size: 0.92rem; margin: 0; }
  .hero .badge {
    display: inline-flex;
    background: rgba(30, 58, 95, 0.5);
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 20px;
    padding: 0.25rem 0.75rem;
    font-size: 0.72rem;
    color: #38bdf8;
    margin-right: 0.5rem;
    margin-top: 1rem;
  }
  .stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    width: 100% !important;
  }
  .summary-bar {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.08), rgba(59, 130, 246, 0.08));
    border: 1px solid rgba(56, 189, 248, 0.15);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
  }
  .summary-bar .title { color: #e2e8f0; font-weight: 700; font-size: 1rem; }

  /* Scrollable answer panels (full text visible) */
  .answer-box {
    border: 2px solid #38bdf8;
    border-radius: 8px;
    padding: 14px 16px;
    min-height: 140px;
    max-height: 520px;
    overflow: auto;
    background: linear-gradient(180deg, #0c1222 0%, #0f172a 100%);
    margin: 0.35rem 0 1rem 0;
    box-sizing: border-box;
  }
  .answer-box.answer-box-base {
    border-color: #64748b;
    background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
  }
  .answer-box pre {
    margin: 0;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.86rem;
    line-height: 1.55;
    color: #e2e8f0;
    white-space: pre-wrap;
    word-wrap: break-word;
  }
  .answer-box.answer-box-base pre { color: #cbd5e1; }

  .input-panel {
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 12px 14px;
    background: rgba(15, 23, 42, 0.6);
    margin-bottom: 10px;
  }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = FINETUNED_PATH
DOMAINS = ["DSA", "DBMS", "OS", "CN", "ML"]

DOMAIN_DESC = {
    "DSA": "Data Structures & Algorithms",
    "DBMS": "Database Management Systems",
    "OS": "Operating Systems",
    "CN": "Computer Networks",
    "ML": "Machine Learning",
}

PLACEHOLDER_Q = {
    "DSA": "e.g. What is the time complexity of quicksort?",
    "DBMS": "e.g. What is database normalization?",
    "OS": "e.g. What is a deadlock and how do you prevent it?",
    "CN": "e.g. What is the difference between TCP and UDP?",
    "ML": "e.g. What is overfitting in machine learning?",
}

PLACEHOLDER_A = {
    "DSA": "e.g. Quicksort is usually O(n log n) but worst case is O(n^2).",
    "DBMS": "e.g. Normalization organizes data and reduces redundancy.",
    "OS": "e.g. Deadlock is when processes wait for each other forever.",
    "CN": "e.g. TCP is reliable and UDP is faster.",
    "ML": "e.g. Overfitting is when the model memorizes training data.",
}


def _streamlit_ft_dtype():
    """Match evaluation subprocess: float16 on CPU to halve weight RAM vs float32."""
    return torch.bfloat16 if torch.cuda.is_available() else torch.float16


def _load_tokenizer_for_path(path: str):
    cfg = os.path.join(path, "tokenizer_config.json")
    if os.path.isfile(cfg):
        return load_tokenizer_for_t5_checkpoint(path, BASE_MODEL_NAME)
    return load_tokenizer(BASE_MODEL_NAME)


def _load_t5_app(path: str, dtype: torch.dtype):
    try:
        return T5ForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except Exception:
        if dtype is not torch.float32:
            return T5ForConditionalGeneration.from_pretrained(
                path,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
        raise


@st.cache_resource(show_spinner=False)
def load_ft_model():
    if not os.path.exists(MODEL_PATH):
        return None, None, f"Fine-tuned model not found at '{MODEL_PATH}'."
    try:
        dtype = _streamlit_ft_dtype()
        tok = _load_tokenizer_for_path(MODEL_PATH)
        model = _load_t5_app(MODEL_PATH, dtype)
        model.eval()
        return model, tok, None
    except Exception as e:
        return None, None, str(e)


@st.cache_resource(show_spinner=False)
def load_base_model():
    """Pretrained Flan-T5 for side-by-side tab only (same decoding as before subprocess experiment)."""
    try:
        dtype = _streamlit_ft_dtype()
        tok = load_tokenizer(BASE_MODEL_NAME)
        model = _load_t5_app(BASE_MODEL_NAME, dtype)
        model.eval()
        return model, tok, None
    except Exception as e:
        return None, None, str(e)


def _free_cached_models_for_subprocess():
    """Drop in-process T5 so a child process is not competing for the same weights (Windows 1455)."""
    load_ft_model.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _subprocess_env_for_eval():
    """Do not pin OMP=1 — evaluate.py sets thread counts (multi-core for fast/balanced presets)."""
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    return env


def render_answer_box(title: str, text: str, *, variant: str = "ft", widget_key: str = "out"):
    """Large bordered panel; model text is HTML-escaped."""
    st.markdown(f"**{title}**")
    body = html_lib.escape((text or "").strip() or "(empty)")
    css_class = "answer-box answer-box-base" if variant == "base" else "answer-box"
    st.markdown(
        f'<div class="{css_class}" data-key="{html_lib.escape(widget_key)}"><pre>{body}</pre></div>',
        unsafe_allow_html=True,
    )


def load_evaluation_json_path(path: str):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return (
        data["results"],
        data["aggregated_base"],
        data["aggregated_ft"],
        data.get("meta"),
    )


def load_evaluation_json():
    return load_evaluation_json_path(EVAL_JSON)


def _eval_row_key(row: dict):
    return (row.get("domain"), (row.get("question") or "").strip())


def hydrate_eval_with_bundled_base(results: list, agg_base: dict, meta: dict):
    """
    Runs with --skip-base store zero/placeholder base metrics. For the same five fixed
    test prompts, copy base_output and base_metrics from eval_results_bundled.json so the
    dashboard compares real pretrained scores to this run's fine-tuned scores.
    """
    if not meta.get("skip_base"):
        return results, agg_base, meta
    if not os.path.isfile(EVAL_BUNDLED_JSON):
        return results, agg_base, meta
    try:
        bundled_rows, _, _, _ = load_evaluation_json_path(EVAL_BUNDLED_JSON)
    except Exception:
        return results, agg_base, meta

    bmap = {_eval_row_key(b): b for b in bundled_rows}
    out = []
    matched = 0
    for r in results:
        b = bmap.get(_eval_row_key(r))
        if b is None:
            out.append(r)
            continue
        merged = copy.deepcopy(r)
        merged["base_output"] = b.get("base_output", merged.get("base_output", ""))
        merged["base_metrics"] = copy.deepcopy(
            b.get("base_metrics") or merged.get("base_metrics") or {}
        )
        if b.get("prompt_base"):
            merged["prompt_base"] = b["prompt_base"]
        out.append(merged)
        matched += 1

    new_meta = {**meta, "hydrated_base_from_bundled": True}
    if matched < len(results):
        new_meta["hydrated_base_partial"] = True

    metric_keys = ["bleu", "rouge_l", "word_overlap", "keyword_cov", "word_count"]
    n = len(out)
    if n == 0:
        return results, agg_base, meta
    new_agg = {
        k: round(sum(x["base_metrics"][k] for x in out) / n, 4) for k in metric_keys
    }
    return out, new_agg, new_meta


def run_evaluation_in_subprocess(*, skip_base: bool, eval_preset: str = "balanced"):
    """
    Separate process for eval. Caller should call _free_cached_models_for_subprocess() first
    so Streamlit is not holding a second copy of the fine-tuned weights (common cause of 1455).
    """
    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--save-json",
        "--eval-preset",
        eval_preset,
    ]
    if skip_base:
        cmd.append("--skip-base")
    return subprocess.run(
        cmd,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=1200,
        env=_subprocess_env_for_eval(),
    )


def format_metric_val(key: str, v):
    if key == "word_count":
        return int(v)
    return float(v)


EVAL_MODEL_COLOR_SCALE = alt.Scale(
    domain=["Base", "Fine-tuned"],
    range=["#64748b", "#38bdf8"],
)


def _per_domain_long_df(results: list, metric_key: str) -> pd.DataFrame:
    rows = []
    for r in sorted(results, key=lambda x: x["domain"]):
        rows.append(
            {"Domain": r["domain"], "Model": "Base", "value": float(r["base_metrics"][metric_key])}
        )
        rows.append(
            {"Domain": r["domain"], "Model": "Fine-tuned", "value": float(r["ft_metrics"][metric_key])}
        )
    return pd.DataFrame(rows)


def render_per_domain_metric_chart(results: list, metric_key: str, metric_title: str) -> None:
    """Grouped bars; Y max from data (no clipping); labels use numeric dy (Altair v6-safe)."""
    plot_df = _per_domain_long_df(results, metric_key)
    domain_order = sorted({r["domain"] for r in results})
    vmax = float(plot_df["value"].max())
    if vmax != vmax or vmax <= 0:
        ymax = 0.01
    else:
        ymax = vmax * 1.22
    y_scale = alt.Scale(domainMin=0, domainMax=ymax, nice=False, zero=True)

    x_enc = alt.X(
        "Domain:N",
        sort=domain_order,
        title="Domain",
        axis=alt.Axis(labelAngle=0, labelPadding=8),
    )
    x_off = alt.XOffset("Model:N")
    y_enc = alt.Y(
        "value:Q",
        title=metric_title,
        axis=alt.Axis(format=".4f", titlePadding=10),
        scale=y_scale,
    )

    bars = (
        alt.Chart(plot_df)
        .mark_bar()
        .encode(
            x=x_enc,
            xOffset=x_off,
            y=y_enc,
            color=alt.Color(
                "Model:N",
                legend=alt.Legend(
                    title="Model",
                    orient="top",
                    direction="horizontal",
                    labelFontSize=12,
                ),
                scale=EVAL_MODEL_COLOR_SCALE,
            ),
            tooltip=[
                alt.Tooltip("Domain:N", title="Domain"),
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("value:Q", title=metric_title, format=".6f"),
            ],
        )
    )
    labels = (
        alt.Chart(plot_df)
        .mark_text(
            align="center",
            baseline="bottom",
            dy=-5,
            fontSize=10,
            color="#e2e8f0",
        )
        .encode(
            x=x_enc,
            xOffset=x_off,
            y=alt.Y("value:Q", scale=y_scale),
            text=alt.Text("value:Q", format=".4f"),
        )
    )
    chart = (
        (bars + labels)
        .properties(height=440)
        .configure_axis(grid=True, gridOpacity=0.25)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True)


def render_aggregate_delta_chart(agg_base: dict, agg_ft: dict) -> None:
    """Single chart: fine-tuned minus base (avoids mixing BLEU vs ROUGE scales on one axis)."""
    pairs = [
        ("bleu", "BLEU"),
        ("rouge_l", "ROUGE-L"),
        ("word_overlap", "Word overlap"),
        ("keyword_cov", "Keyword coverage"),
    ]
    rows = []
    for key, label in pairs:
        rows.append(
            {
                "Metric": label,
                "delta": float(agg_ft[key]) - float(agg_base[key]),
            }
        )
    df = pd.DataFrame(rows)
    order = [label for _, label in pairs]
    dmax = float(df["delta"].abs().max())
    if dmax != dmax or dmax <= 0:
        xpad = 0.01
    else:
        xpad = dmax * 1.25
    chart = (
        alt.Chart(df)
        .mark_bar(size=22)
        .encode(
            y=alt.Y("Metric:N", sort=order, title=None, axis=alt.Axis(labelPadding=12)),
            x=alt.X(
                "delta:Q",
                title="Change (fine-tuned − base); right = fine-tuned scored higher",
                axis=alt.Axis(format=".4f"),
                scale=alt.Scale(domain=(-xpad, xpad), nice=False, zero=True),
            ),
            color=alt.condition(
                alt.datum.delta >= 0,
                alt.value("#38bdf8"),
                alt.value("#f97316"),
            ),
            tooltip=[
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("delta:Q", title="Δ", format=".6f"),
            ],
        )
        .properties(height=260)
        .configure_axis(grid=True, gridOpacity=0.25)
        .configure_view(strokeWidth=0)
        .configure_axis(domain=False)
    )
    st.altair_chart(chart, use_container_width=True)


def render_aggregate_dashboard(agg_base: dict, agg_ft: dict, *, base_was_skipped: bool):
    metric_keys = [
        ("bleu", "BLEU"),
        ("rouge_l", "ROUGE-L"),
        ("word_overlap", "Word overlap"),
        ("keyword_cov", "Keyword coverage"),
        ("word_count", "Avg words"),
    ]
    for key, label in metric_keys:
        bv = format_metric_val(key, agg_base[key])
        fv = format_metric_val(key, agg_ft[key])
        c1, c2 = st.columns(2)
        with c1:
            st.metric(f"Base — {label}", bv)
        with c2:
            if base_was_skipped:
                st.metric(f"Fine-tuned — {label}", fv)
            else:
                if key == "word_count":
                    delta = int(fv) - int(bv)
                else:
                    delta = round(float(fv) - float(bv), 4)
                st.metric(f"Fine-tuned — {label}", fv, delta=delta)

    if base_was_skipped:
        st.caption(
            "Base metrics are **placeholders** (pretrained model was not run). "
            "Ignore comparisons to base; the fine-tuned scores are vs reference answers only."
        )
    else:
        st.markdown("##### At a glance: did fine-tuning help?")
        st.caption(
            "Bars show **fine-tuned score minus base** for each metric. Cyan = fine-tuned higher; "
            "orange = base higher. (Avg words is only in the metrics above.)"
        )
        render_aggregate_delta_chart(agg_base, agg_ft)


st.markdown("""
<div class="hero">
  <h1>Interview Answer Improver</h1>
  <p>Fine-tuned AI for Computer Science interviews (Google Flan-T5)</p>
  <div><span class="badge">flan-t5-base</span><span class="badge">~248M params</span></div>
</div>
""", unsafe_allow_html=True)

tab_improver, tab_comparison, tab_metrics = st.tabs([
    "Improver", "Side-by-side comparison", "Evaluation",
])

with tab_improver:
    col1, col2 = st.columns([1, 2])
    with col1:
        domain = st.selectbox(
            "Domain",
            options=DOMAINS,
            format_func=lambda d: f"{d} — {DOMAIN_DESC[d]}",
            key="improver_domain",
        )
    with col2:
        question = st.text_area(
            "Interview question",
            placeholder=PLACEHOLDER_Q.get(domain, ""),
            height=120,
            key="improver_question",
        )

    weak_answer = st.text_area(
        "Your answer (weak / incomplete)",
        placeholder=PLACEHOLDER_A.get(domain, ""),
        height=120,
        key="improver_weak",
    )

    if st.button("Improve answer", type="primary", use_container_width=True, key="btn_improver"):
        if not question.strip() or not weak_answer.strip():
            st.warning("Enter both a question and an answer.")
        else:
            with st.spinner("Loading model (if needed) and generating..."):
                ft_model, ft_tokenizer, model_error = load_ft_model()
                if model_error:
                    st.error(f"Model error: {model_error}")
                else:
                    try:
                        improved = generate_improved_answer(
                            ft_model,
                            ft_tokenizer,
                            question.strip(),
                            weak_answer.strip(),
                            model_role="finetuned",
                        )
                    except Exception as e:
                        st.error(f"Generation error: {e}")
                    else:
                        render_answer_box(
                            f"AI-improved answer ({domain})",
                            improved,
                            variant="ft",
                            widget_key="improver_out",
                        )

with tab_comparison:
    st.caption(
        "Loads **base + fine-tuned** in this app (faster, same quality as before). "
        "If Windows reports **error 1455**, close other apps or use **Improver** only."
    )
    colA, colB = st.columns(2)
    with colA:
        comp_domain = st.selectbox("Domain", DOMAINS, key="comp_domain")
    with colB:
        comp_question = st.text_input(
            "Interview question",
            "What is a binary search algorithm?",
            key="comp_question",
        )

    comp_weak = st.text_area(
        "Weak answer",
        "It searches a sorted array by breaking it in half.",
        height=120,
        key="comp_weak",
    )

    if st.button("Run comparison", type="primary", use_container_width=True, key="btn_compare"):
        cq, cw = comp_question.strip(), comp_weak.strip()
        if not cq or not cw:
            st.warning("Enter both a question and a weak answer.")
        else:
            with st.spinner("Loading models and generating..."):
                ft_model, ft_tokenizer, ft_err = load_ft_model()
                base_model, base_tokenizer, base_err = load_base_model()
            if ft_err:
                st.error(f"Fine-tuned model: {ft_err}")
            elif base_err:
                st.error(f"Base model: {base_err}")
            else:
                with st.spinner("Generating from both models..."):
                    try:
                        base_ans = generate_improved_answer(
                            base_model, base_tokenizer, cq, cw, model_role="base"
                        )
                        ft_ans = generate_improved_answer(
                            ft_model, ft_tokenizer, cq, cw, model_role="finetuned"
                        )
                    except Exception as e:
                        st.error(f"Generation error: {e}")
                    else:
                        c1, c2 = st.columns(2)
                        with c1:
                            render_answer_box(
                                "Base model (no fine-tuning)",
                                base_ans,
                                variant="base",
                                widget_key="compare_base",
                            )
                        with c2:
                            render_answer_box(
                                "Fine-tuned model",
                                ft_ans,
                                variant="ft",
                                widget_key="compare_ft",
                            )

with tab_metrics:
    st.markdown("""
    <div class="summary-bar">
      <div class="title">Model evaluation</div>
      <div style="color:#94a3b8; font-size:0.85rem;">
        Base vs fine-tuned on 5 fixed test prompts (BLEU, ROUGE-L, overlap, keywords)
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Evaluation runs in a **separate process**. Before each run, the app **drops the "
        "in-memory fine-tuned model** so weights are not loaded twice (Streamlit + subprocess) — "
        "that double load often causes Windows **error 1455**. After eval, use **Improve answer** "
        "again to reload the model. Keep **Skip base model** on unless you have plenty of RAM."
    )

    skip_base = st.checkbox(
        "Skip base model (recommended — only scores the fine-tuned model vs references)",
        value=True,
        key="eval_skip_base",
    )
    eval_preset = st.radio(
        "Evaluation speed (decode settings)",
        options=["balanced", "fast", "match"],
        index=0,
        horizontal=True,
        key="eval_preset_radio",
        format_func=lambda x: {
            "fast": "Fast — 2 beams (~quickest)",
            "balanced": "Balanced — 4 beams + multi-core CPU (default)",
            "match": "Match Improver — 6 beams (slow; same style as Improve answer)",
        }[x],
    )

    col_ev1, col_ev2, col_ev3 = st.columns(3)
    with col_ev1:
        run_eval = st.button(
            "Run full evaluation",
            type="primary",
            use_container_width=True,
            key="btn_eval",
        )
    with col_ev2:
        load_saved = st.button(
            "Load saved results",
            use_container_width=True,
            key="btn_eval_load",
            disabled=not os.path.isfile(EVAL_JSON),
        )
    with col_ev3:
        load_bundled = st.button(
            "Bundled sample (no models)",
            use_container_width=True,
            key="btn_eval_bundled",
            disabled=not os.path.isfile(EVAL_BUNDLED_JSON),
            help="Use if Windows error 1455 or low RAM prevents loading weights.",
        )

    if load_bundled:
        try:
            results, agg_base, agg_ft, meta = load_evaluation_json_path(EVAL_BUNDLED_JSON)
        except Exception as e:
            st.error(f"Could not read bundled file: {e}")
        else:
            st.session_state["eval_results"] = results
            st.session_state["eval_agg_base"] = agg_base
            st.session_state["eval_agg_ft"] = agg_ft
            st.session_state["eval_meta"] = meta or {}
            st.success("Loaded bundled evaluation snapshot (charts work without loading T5).")

    if load_saved:
        try:
            results, agg_base, agg_ft, meta = load_evaluation_json()
        except Exception as e:
            st.error(f"Could not read {EVAL_JSON}: {e}")
        else:
            st.session_state["eval_results"] = results
            st.session_state["eval_agg_base"] = agg_base
            st.session_state["eval_agg_ft"] = agg_ft
            st.session_state["eval_meta"] = meta or {}
            st.success("Loaded evaluation results from disk.")

    if run_eval:
        with st.spinner(
            "Freeing in-app model memory, then running evaluation… "
            "(Fast: often a few minutes on CPU; Match Improver can take much longer.)"
        ):
            try:
                _free_cached_models_for_subprocess()
                proc = run_evaluation_in_subprocess(
                    skip_base=skip_base,
                    eval_preset=eval_preset,
                )
            except subprocess.TimeoutExpired:
                st.session_state.pop("eval_results", None)
                st.error("Evaluation timed out (20 min). Try running `python evaluation/evaluate.py` in a terminal.")
            except Exception as e:
                st.session_state.pop("eval_results", None)
                st.error(f"Could not start evaluation: {e}")
            else:
                if proc.returncode != 0:
                    st.session_state.pop("eval_results", None)
                    log = (proc.stderr or proc.stdout or "No output").strip()
                    st.error("Evaluation subprocess exited with an error. Log:")
                    st.code(log[:16000], language=None)
                    if "1455" in log or "paging file" in log.lower():
                        st.warning(
                            "**Windows ran out of virtual memory (error 1455).** The app already "
                            "freed the in-memory model before eval; if this persists, try: (1) close "
                            "other apps and increase the **page file** in Windows settings, (2) stop "
                            "Streamlit and run `python evaluation\\evaluate.py --save-json --skip-base` "
                            "from a terminal, or (3) **Bundled sample (no models)** for a static dashboard."
                        )
                else:
                    try:
                        results, agg_base, agg_ft, meta = load_evaluation_json()
                    except Exception as e:
                        st.session_state.pop("eval_results", None)
                        st.error(f"Evaluation ran but results file could not be read: {e}")
                    else:
                        st.session_state["eval_results"] = results
                        st.session_state["eval_agg_base"] = agg_base
                        st.session_state["eval_agg_ft"] = agg_ft
                        st.session_state["eval_meta"] = meta or {}
                        st.success("Evaluation complete.")

    if "eval_results" in st.session_state:
        eval_meta_raw = dict(st.session_state.get("eval_meta") or {})
        results, agg_base, disp_meta = hydrate_eval_with_bundled_base(
            copy.deepcopy(st.session_state["eval_results"]),
            copy.deepcopy(st.session_state["eval_agg_base"]),
            eval_meta_raw,
        )
        agg_ft = st.session_state["eval_agg_ft"]

        if disp_meta.get("hydrated_base_from_bundled"):
            st.success(
                "Base column uses **reference pretrained outputs** from "
                "`evaluation/eval_results_bundled.json` (same five test questions). "
                "**Fine-tuned** scores and text are from your loaded or just-completed run."
            )
            if disp_meta.get("hydrated_base_partial"):
                st.warning(
                    "Some rows did not match the bundled file; those domains still show skip-base placeholders."
                )
        elif disp_meta.get("bundled_snapshot"):
            st.info(
                "Showing a **bundled evaluation snapshot** (no live model run). "
                "Use **Run full evaluation** after freeing RAM or run `evaluate.py` on another machine, "
                "then **Load saved results**."
            )
        elif disp_meta.get("skip_base"):
            st.info(
                "This run **did not load the pretrained base model**, and "
                "`eval_results_bundled.json` was missing or unreadable — base scores stay at zero. "
                "Restore that file or uncheck **Skip base model** if you have enough RAM."
            )

        ep = disp_meta.get("eval_preset")
        if ep:
            st.caption(
                f"Eval decode preset in this file: **{ep}**. "
                "If ROUGE/BLEU look worse than the Improver tab, re-run with **Match Improver** "
                "(or compare only after using that preset)."
            )

        st.subheader("Aggregated metrics")
        render_aggregate_dashboard(
            agg_base,
            agg_ft,
            base_was_skipped=bool(disp_meta.get("skip_base"))
            and not disp_meta.get("hydrated_base_from_bundled"),
        )

        st.markdown("---")
        st.subheader("Per-domain comparison")

        chart_metrics = ["bleu", "rouge_l", "word_overlap", "keyword_cov"]
        chart_labels = {
            "bleu": "BLEU",
            "rouge_l": "ROUGE-L",
            "word_overlap": "Word overlap",
            "keyword_cov": "Keyword coverage",
        }

        st.caption(
            "**Gray** = base · **Cyan** = fine-tuned. Bars show values on top (Altair v6-safe). "
            "Y-axis fits the largest score so nothing is clipped. "
            "BLEU is strict vs the reference—use ROUGE-L / keywords too."
        )

        selected_metric = st.selectbox(
            "Metric to plot",
            options=chart_metrics,
            format_func=lambda m: chart_labels[m],
            key="chart_metric",
        )

        render_per_domain_metric_chart(results, selected_metric, chart_labels[selected_metric])

        table_df = pd.DataFrame(
            {
                "Domain": [r["domain"] for r in sorted(results, key=lambda x: x["domain"])],
                "Base": [r["base_metrics"][selected_metric] for r in sorted(results, key=lambda x: x["domain"])],
                "Fine-tuned": [r["ft_metrics"][selected_metric] for r in sorted(results, key=lambda x: x["domain"])],
            }
        )
        table_df["Δ (FT − Base)"] = table_df["Fine-tuned"] - table_df["Base"]
        st.markdown(f"**Numbers for {chart_labels[selected_metric]}** (same as chart)")
        st.dataframe(
            table_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Domain": st.column_config.TextColumn("Domain", width="small"),
                "Base": st.column_config.NumberColumn("Base", format="%.6f"),
                "Fine-tuned": st.column_config.NumberColumn("Fine-tuned", format="%.6f"),
                "Δ (FT − Base)": st.column_config.NumberColumn("Δ (FT − Base)", format="%.6f"),
            },
        )

        st.markdown("---")
        st.subheader("Detailed outputs")
        for idx, res in enumerate(results):
            with st.expander(f"{res['domain']} — {res['question']}", expanded=False):
                d1, d2 = st.columns(2)
                with d1:
                    render_answer_box(
                        "Base model output",
                        res["base_output"],
                        variant="base",
                        widget_key=f"ev_base_{idx}",
                    )
                    bm = res["base_metrics"]
                    st.dataframe(
                        pd.DataFrame({
                            "Metric": ["BLEU", "ROUGE-L", "Word overlap", "Keyword cov.", "Words"],
                            "Value": [
                                f"{bm['bleu']:.4f}",
                                f"{bm['rouge_l']:.4f}",
                                f"{bm['word_overlap']:.4f}",
                                f"{bm['keyword_cov']:.4f}",
                                bm["word_count"],
                            ],
                        }),
                        hide_index=True,
                        use_container_width=True,
                    )
                with d2:
                    render_answer_box(
                        "Fine-tuned output",
                        res["finetuned_output"],
                        variant="ft",
                        widget_key=f"ev_ft_{idx}",
                    )
                    fm = res["ft_metrics"]
                    st.dataframe(
                        pd.DataFrame({
                            "Metric": ["BLEU", "ROUGE-L", "Word overlap", "Keyword cov.", "Words"],
                            "Value": [
                                f"{fm['bleu']:.4f}",
                                f"{fm['rouge_l']:.4f}",
                                f"{fm['word_overlap']:.4f}",
                                f"{fm['keyword_cov']:.4f}",
                                fm["word_count"],
                            ],
                        }),
                        hide_index=True,
                        use_container_width=True,
                    )

    metrics_path = os.path.join(BASE_DIR, "training", "training_metrics.json")
    if os.path.exists(metrics_path):
        st.markdown("---")
        st.subheader("Training metrics (JSON)")
        with open(metrics_path, encoding="utf-8") as f:
            st.json(json.load(f))

st.divider()
st.caption(
    "If the app will not open in the browser after a crash, try a free port: "
    "`streamlit run frontend/app.py --server.port 8503` (from the project folder), "
    "or close stuck Python processes in Task Manager."
)
