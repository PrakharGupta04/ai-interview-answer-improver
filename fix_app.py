import re

with open("frontend/app.py", "r", encoding="utf-8") as f:
    code = f.read()

# 1. Replace prompt in generate()
old_prompt = """    prompt = (
        f"Improve this interview answer.\\n"
        f"Question: {question.strip()}\\n"
        f"Weak Answer: {weak_answer.strip()}\\n"
        f"Instructions: Construct a comprehensive professional response. "
        f"Include definition, explanation, and complexity when applicable."
    )"""
new_prompt = """    # Enforce EXACT training structure.
    prompt = (
        f"Improve this interview answer.\\n"
        f"Question: {question.strip()}\\n"
        f"Weak Answer: {weak_answer.strip()}"
    )"""
code = code.replace(old_prompt, new_prompt)

# 2. Replace generate() params
old_params = """            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            do_sample=True,
            temperature=0.5,
            top_p=0.9,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=1.8,"""
new_params = """            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            early_stopping=True,
            no_repeat_ngram_size=3,
            length_penalty=1.8,"""
code = code.replace(old_params, new_params)

# 3. Fix HTML leak by replacing newlines or just using replace('\n', '')
code = code.replace('st.markdown(f\'<div class="output-header">✅ AI-Improved Answer — {domain}</div>\', unsafe_allow_html=True)', 'st.markdown(f\'<div class="output-header">✅ AI-Improved Answer — {domain}</div>\'.replace("\\n", ""), unsafe_allow_html=True)')
code = code.replace('st.markdown(f\'<div class="output-box">{formatted}</div>\', unsafe_allow_html=True)', 'st.markdown(f\'<div class="output-box">{formatted}</div>\'.replace("\\n", ""), unsafe_allow_html=True)')
code = code.replace('st.markdown(\'<div class="output-header">🤖 BASE MODEL</div>\', unsafe_allow_html=True)', 'st.markdown(\'<div class="output-header">🤖 BASE MODEL</div>\'.replace("\\n", ""), unsafe_allow_html=True)')
code = code.replace('st.markdown(f\'<div class="output-box-base">{format_output_html(base_ans, is_base=True)}</div>\', unsafe_allow_html=True)', 'st.markdown(f\'<div class="output-box-base">{format_output_html(base_ans, is_base=True)}</div>\'.replace("\\n", ""), unsafe_allow_html=True)')
code = code.replace('st.markdown(\'<div class="output-header">✅ FINE-TUNED MODEL</div>\', unsafe_allow_html=True)', 'st.markdown(\'<div class="output-header">✅ FINE-TUNED MODEL</div>\'.replace("\\n", ""), unsafe_allow_html=True)')
code = code.replace('st.markdown(cards_html, unsafe_allow_html=True)', 'st.markdown(cards_html.replace("\\n", ""), unsafe_allow_html=True)')

hero_replace = """st.markdown(\"\"\"
<div class="hero">
  <h1>🎯 Interview Answer Improver</h1>
  <p>Fine-tuned AI for Computer Science interviews — powered by Google Flan-T5</p>
  <div style="margin-top: 1rem;">
    <span class="badge">📐 flan-t5-base</span>
    <span class="badge">🧠 248M params</span>
  </div>
</div>
\"\"\", unsafe_allow_html=True)"""
hero_new = """st.markdown(\"\"\"
<div class="hero">
  <h1>🎯 Interview Answer Improver</h1>
  <p>Fine-tuned AI for Computer Science interviews — powered by Google Flan-T5</p>
  <div style="margin-top: 1rem;">
    <span class="badge">📐 flan-t5-base</span>
    <span class="badge">🧠 248M params</span>
  </div>
</div>
\"\"\".replace("\\n", ""), unsafe_allow_html=True)"""
code = code.replace(hero_replace, hero_new)

summary_replace = """    st.markdown(\"\"\"
    <div class="summary-bar">
      <div class="title">📊 Model Evaluation Dashboard</div>
      <div style="color:#94a3b8; font-size:0.85rem;">
        Compare base flan-t5-base vs fine-tuned model across 5 CS domains with BLEU, ROUGE-L and more
      </div>
    </div>
    \"\"\", unsafe_allow_html=True)"""
summary_new = """    st.markdown(\"\"\"
    <div class="summary-bar">
      <div class="title">📊 Model Evaluation Dashboard</div>
      <div style="color:#94a3b8; font-size:0.85rem;">
        Compare base flan-t5-base vs fine-tuned model across 5 CS domains with BLEU, ROUGE-L and more
      </div>
    </div>
    \"\"\".replace("\\n", ""), unsafe_allow_html=True)"""
code = code.replace(summary_replace, summary_new)

# 4. Fix session state for evaluation run
eval_block_old = """    if st.button("📊 Run Full Evaluation", type="primary", use_container_width=True, key="btn_eval"):
        with st.spinner("Running evaluation across 5 domains (this may take 1-2 minutes)..."):
            results, agg_base, agg_ft = get_evaluation_results(
                base_model, base_tokenizer, ft_model, ft_tokenizer, verbose=False
            )

        st.success("✅ Evaluation complete!")

        # ── Summary Metric Cards ──"""

eval_block_new = """    if st.button("📊 Run Full Evaluation", type="primary", use_container_width=True, key="btn_eval"):
        with st.spinner("Running evaluation across 5 domains (this may take 1-2 minutes)..."):
            results, agg_base, agg_ft = get_evaluation_results(
                base_model, base_tokenizer, ft_model, ft_tokenizer, verbose=False
            )
            st.session_state["eval_results"] = results
            st.session_state["eval_agg_base"] = agg_base
            st.session_state["eval_agg_ft"] = agg_ft

        st.success("✅ Evaluation complete!")

    if "eval_results" in st.session_state:
        results = st.session_state["eval_results"]
        agg_base = st.session_state["eval_agg_base"]
        agg_ft = st.session_state["eval_agg_ft"]

        # ── Summary Metric Cards ──"""
code = code.replace(eval_block_old, eval_block_new)

# 4.5 We need to indent everything between `# ── Summary Metric Cards ──` and `metrics_path =`
# Find the start and end of the block to indent
start_idx = code.find('        # ── Summary Metric Cards ──')
end_idx = code.find('    metrics_path = os.path.join(BASE_DIR, "training", "training_metrics.json")')

if start_idx != -1 and end_idx != -1:
    block_to_indent = code[start_idx:end_idx]
    # indent by 4 spaces
    indented_block = "\\n".join("    " + line if line.strip() else line for line in block_to_indent.split("\\n"))
    code = code[:start_idx] + indented_block + code[end_idx:]

with open("frontend/app.py", "w", encoding="utf-8") as f:
    f.write(code)

print("Modifications applied successfully.")
