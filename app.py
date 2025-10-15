import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt
from utils import (
    text_from_file,
    preprocess_texts,
    vectorize_texts,
    run_lda,
    get_topic_keywords,
    plot_topic_distribution,
)


def analyze(input_text, uploaded_file, n_topics, n_top_words):
    texts = []
    if uploaded_file is not None:
        file_text = text_from_file(uploaded_file.name)
        if file_text:
            texts.append(file_text)
    if input_text and input_text.strip():
        texts.append(input_text)

    if len(texts) == 0:
        return "لم يتم إدخال أي نص أو ملف.", None, None

    cleaned = preprocess_texts(texts)
    vectorizer, dtm = vectorize_texts(cleaned)
    lda_model = run_lda(dtm, n_topics)
    topics = get_topic_keywords(lda_model, vectorizer, n_top_words)
    topics_df = pd.DataFrame(
        [{"topic": f"Topic {i}", "keywords": ", ".join(words)} for i, words in enumerate(topics)]
    )
    fig = plot_topic_distribution(lda_model, dtm)
    return topics_df, fig, "نجح التحليل"


with gr.Blocks() as demo:
    gr.Markdown("# Topic Modeling Web App")
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(lines=8, label="أدخل نصًا أو انسخ/ألصق محتوى")
            uploaded_file = gr.File(label="أو ارفع ملف TXT/PDF (اختياري)")
            n_topics = gr.Slider(minimum=2, maximum=20, step=1, value=5, label="عدد المواضيع")
            n_top_words = gr.Slider(minimum=3, maximum=20, step=1, value=8, label="عدد الكلمات لكل موضوع")
            run_btn = gr.Button("تحليل")
        with gr.Column():
            topics_out = gr.Dataframe(headers=["topic", "keywords"], label="المواضيع المكتشفة")
            fig_out = gr.Plot(label="توزيع المواضيع")
            status = gr.Textbox(label="الحالة", interactive=False)

    run_btn.click(analyze, inputs=[input_text, uploaded_file, n_topics, n_top_words], outputs=[topics_out, fig_out, status])

if __name__ == "__main__":
    demo.launch()
