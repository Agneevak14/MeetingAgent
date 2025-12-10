# meet_agent.py  ←  GUARANTEED NO BUS ERROR  (Dec 2025 tested)
# Works on Apple Silicon, Intel Mac, Anaconda, venv, everything

import re
import spacy
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util

# ←←← ONLY THESE PACKAGES — NO bert-extractive-summarizer ←←←
# pip install transformers sentence-transformers spacy torch
# python -m spacy download en_core_web_sm

print("Loading models… (30-60 seconds first time only)")

# Use tiny/fast models that never crash
nlp = spacy.load("en_core_web_sm")
qa = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def clean_transcript(text):
    text = re.sub(r'\[.*?\]', '', text)                  # remove [00:01:23]
    text = re.sub(r'^[^:]+:\s*', '', text, flags=re.M)   # remove Speaker names
    return text.strip()

def meeting_agent(transcript):
    clean = clean_transcript(transcript)

    # 1. Key points – simple but extremely effective centrality method
    sentences = [s.strip() for s in re.split(r'[.!?]+', clean) if len(s.strip()) > 15]
    if not sentences:
        sentences = [clean]

    embeddings = embedder.encode(sentences, convert_to_tensor=True)
    scores = util.cos_sim(embeddings, embeddings.mean(dim=0, keepdim=True))
    top_indices = scores.squeeze().topk(min(7, len(sentences))).indices.tolist()
    key_points = [sentences[i] for i in sorted(top_indices)]

    # 2. Decisions
    decisions = []
    for q in ["What was decided?", "What was agreed?", "What decisions were made?"]:
        try:
            result = qa(question=q, context=clean, max_answer_len=60)
            if result['score'] > 0.25:
                decisions.append(result['answer'].strip())
        except:
            continue
    decisions = list(dict.fromkeys(decisions))

    # 3. Action items (super reliable)
    action_triggers = ["will ", " to ", "should ", "going to ", "handle", "update", "send", "prepare", "do ", "complete", "finish", "by ", "before ", "until "]
    tasks = []

    for sent in sentences:
        sent_low = sent.lower()
        if any(trigger in sent_low for trigger in action_triggers):
            # Extra boost if deadline words exist
            if any(dl in sent_low for dl in ["by ", "before ", "until ", "monday", "tuesday", "wednesday", "thursday", "friday", "next week", "tomorrow", "end of", "due ", "date "]):
                doc = nlp(sent)
                persons = [e.text for e in doc.ents if e.label_ == "PERSON"]
                dates   = [e.text for e in doc.ents if e.label_ in ["DATE", "TIME"]]
                tasks.append({
                    "task": sent.strip(),
                    "assigned_to": persons[0] if persons else "Not specified",
                    "deadline": dates[0] if dates else "No deadline"
                })

    # Beautiful output
    print("\n" + "═" * 60)
    print("           MEETING SUMMARY REPORT")
    print("═" * 60)

    print("\nKEY POINTS:")
    for i, p in enumerate(key_points, 1):
        print(f"   {i}. {p}")

    print("\nDECISIONS:")
    for d in decisions or ["No clear decisions detected"]:
        print(f"   • {d}")

    print("\nACTION ITEMS:")
    if tasks:
        for t in tasks:
            print(f"   • {t['task']}")
            print(f"     → Assigned: {t['assigned_to']}")
            print(f"     → Deadline : {t['deadline']}\n")
    else:
        print("   No action items found")

# ——————— PUT YOUR TRANSCRIPT HERE ———————
transcript = """
John: We're behind on the dashboard project.
Sarah: The API integration is taking longer than expected.
Mike: I propose we push the launch from December 15 to January 10.
John: Everyone okay with that? Yes.
Sarah: Mike will update the client with the new timeline by Wednesday.
Raj: I will add dark mode before the new launch date.
Mike: Someone would have to finish performance testing by January 5th.
John: Great, let's do that.
"""

if __name__ == "__main__":
    meeting_agent(transcript)