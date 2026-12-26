"""DialectGuard demo: a simulated game chat with live moderation.   Owner: Abdallah

    python app/app.py            then open the address it prints
    python app/app.py --share    temporary public link (needs internet)

Messages stay in memory only; nothing is written to disk.
"""
import argparse
import html
import os
import sys
from pathlib import Path

# No usage statistics leave the laptop.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from dialectguard.blocklist import blocked_words
from dialectguard.config import LABELS
from dialectguard.explain import word_importance
from dialectguard.models import available_models, load_model

STYLE = {"clean": ("✅", "#16a34a"), "offensive": ("⚠️", "#d97706"),
         "hate": ("⛔", "#dc2626"), "review": ("👀", "#6366f1")}
PLAYERS = ["Player1", "Player2", "Player3"]
# Only these appear in the demo: loading every experiment model would fill the GPU.
SHOWN = ["marbert_franco", "marbert", "arabert", "camelbert", "small_distilled", "logreg", "svm"]
_cache: dict = {}


def demo_models() -> list[str]:
    ready = available_models()
    return [name for name in SHOWN if name in ready] or ready[:1]


def get_model(name):
    if name not in _cache:
        _cache[name] = load_model(name)
    return _cache[name]


def decide(probabilities, review_below: float, sensitivity: float) -> str:
    """Turn probabilities into an action.

    A message is flagged once P(offensive)+P(hate) reaches `sensitivity`.
    Unsure cases go to a human instead of being decided automatically.
    """
    harmful = float(probabilities[1] + probabilities[2])
    label = ("clean" if harmful < sensitivity
             else LABELS[1 + int(probabilities[2] > probabilities[1])])
    confidence = 1 - harmful if label == "clean" else harmful
    return "review" if confidence < review_below else label


def chat_html(messages, hide_harmful: bool) -> str:
    if not messages:
        return "<p style='opacity:.6'>No messages yet.</p>"
    rows = []
    for m in messages:
        icon, colour = STYLE[m["decision"]]
        text = html.escape(m["text"])
        if hide_harmful and m["decision"] in ("offensive", "hate"):
            text = "<i>message hidden to protect players</i>"
        rows.append(
            f"<div style='border-left:4px solid {colour};padding:6px 10px;margin:6px 0'>"
            f"<b>{m['player']}</b> {icon} <span style='color:{colour}'>{m['decision']}</span>"
            f"<div dir='auto' style='font-size:1.05em'>{text}</div></div>")
    return "".join(rows)


def explanation(model, text):
    probabilities, pairs = word_importance(model, text)
    top = int(probabilities.argmax())
    spans = []
    for word, score in pairs:
        strong = top != 0 and score > 0.05
        spans += [(word, LABELS[top] if strong else None), (" ", None)]
    scores = {name: float(p) for name, p in zip(LABELS, probabilities)}
    return scores, spans


def send(text, player, messages, model_name, review_below, sensitivity, hide_harmful):
    text = (text or "").strip()[:500]
    if not text or not model_name:
        return gr.update(), messages, chat_html(messages, hide_harmful), None, None
    model = get_model(model_name)
    scores, spans = explanation(model, text)
    decision = decide([scores[n] for n in LABELS], review_below, sensitivity)
    blocked = blocked_words(text)
    if blocked:  # the word list overrules an unsure or mistaken model
        decision = decision if decision == "hate" else "offensive"
        # Show what was decided, not the model's overruled probabilities.
        scores = f"{decision} (word list)"
        spans = []
        for word in text.split():
            spans += [(word, "word list" if blocked_words(word) else None), (" ", None)]
    messages = (messages + [{"player": player, "text": text, "decision": decision}])[-50:]
    return "", messages, chat_html(messages, hide_harmful), scores, spans


def compare(text):
    """Same message through every model: shows what the transformer adds."""
    text = (text or "").strip()[:500]
    if not text:
        return []
    rows = []
    if blocked_words(text):
        rows.append(["word list (always flags)", "offensive", "–", "–", "–"])
    for name in demo_models():
        probs = get_model(name).predict_proba([text])[0]
        rows.append([name, LABELS[int(probs.argmax())]] + [f"{p:.1%}" for p in probs])
    return rows


def build() -> gr.Blocks:
    models = demo_models()
    if not models:
        raise SystemExit("No trained models in models/. Run the training first.")
    preferred = models[0]
    with gr.Blocks(title="DialectGuard") as demo:
        gr.Markdown("# DialectGuard\nModeration for Arabic game chat. "
                    "A research demo: it makes mistakes, so people make the final call.")
        messages = gr.State([])
        with gr.Tab("Game chat"):
            with gr.Row():
                model_name = gr.Dropdown(models, value=preferred, label="Model")
                player = gr.Radio(PLAYERS, value=PLAYERS[0], label="Sending as")
            with gr.Row():
                sensitivity = gr.Slider(0.1, 0.9, 0.5, step=0.05,
                                        label="Flag when harm probability reaches")
                review_below = gr.Slider(0.5, 0.95, 0.7, step=0.05,
                                         label="Ask a human when confidence is below")
                hide_harmful = gr.Checkbox(True, label="Child-safe view (hide harmful)")
            chat = gr.HTML(chat_html([], True))
            box = gr.Textbox(label="Message", placeholder="اكتب رسالة...  /  ektb resala...")
            with gr.Row():
                send_button = gr.Button("Send", variant="primary")
                clear_button = gr.Button("Clear chat")
            with gr.Row():
                scores = gr.Label(label="Last message")
                words = gr.HighlightedText(label="Words that drove the decision",
                                           combine_adjacent=False)
        with gr.Tab("Compare models"):
            other = gr.Textbox(label="Message")
            compare_button = gr.Button("Compare", variant="primary")
            table = gr.Dataframe(headers=["model", "prediction"] + LABELS,
                                 interactive=False)

        inputs = [box, player, messages, model_name, review_below, sensitivity, hide_harmful]
        outputs = [box, messages, chat, scores, words]
        box.submit(send, inputs, outputs)
        send_button.click(send, inputs, outputs)
        clear_button.click(lambda: ([], chat_html([], True), None, None), None,
                           [messages, chat, scores, words])
        hide_harmful.change(chat_html, [messages, hide_harmful], chat)
        compare_button.click(compare, other, table)
        other.submit(compare, other, table)
        # Reloading the page picks up models that finished training meanwhile.
        demo.load(lambda: gr.update(choices=demo_models()), None, model_name)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="open the browser")
    args = parser.parse_args()
    build().launch(share=args.share, server_port=args.port, inbrowser=args.open)
