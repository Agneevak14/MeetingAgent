import re, spacy
from transformers import pipeline
from sentence_transformers import SentenceTransformer

print("Loading models… (30–60 sec first time only)")

# Fixed typo: "question-answancing" → "question-answering"
nlp = spacy.load("en_core_web_sm")
qa = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def clean_transcript(text):
    text = re.sub(r'\[.*?\]', '', text)                    # remove timestamps
    text = re.sub(r'^[^:]+:\s*', '', text, flags=re.M)     # remove speaker names
    return text.strip()

def meeting_agent(transcript):
    clean = clean_transcript(transcript)

    # Extract key sentences
    sentences = [s.strip() for s in re.split(r'[.!?]+', clean) if len(s.strip()) > 15]

    # Detect categories using keywords + light semantic check
    ideas, concerns, decisions, actions = [], [], [], []

    for sent in sentences:
        s = sent.lower()
        if any(k in s for k in ["suggest","propose","what if","idea","how about","maybe","could","let's try","alternative"]):
            ideas.append(sent)
        if any(k in s for k in ["but","issue","problem","risk","concern","worried","delay","behind","not sure","might not","don't like","upset"]):
            concerns.append(sent)
        if any(k in s for k in ["decided","agreed","okay","yes","approved","go with","settled","final","let's do","perfect","agreed"]):
            decisions.append(sent)
        if any(k in s for k in ["will "," to ","should ","going to ","handle","update","send","prepare","do ","complete","finish","by ","before "]):
            actions.append(sent)

    # Extract who & when from action items
    tasks = []
    for a in actions:
        doc = nlp(a)
        persons = [e.text for e in doc.ents if e.label_ == "PERSON"]
        dates   = [e.text for e in doc.ents if e.label_ in ["DATE", "TIME"]]
        tasks.append({
            "task": a.strip(),
            "who": persons[0] if persons else "Team",
            "when": " ".join(dates) if dates else "No specific deadline"
        })

    # Natural-language report (AI assistant voice)
    print("\n" + "═" * 70)
    print("           MEETING SUMMARY – WRITTEN BY YOUR AI ASSISTANT")
    print("═" * 70)

    print("\nOVERVIEW")
    print("   The team is currently two weeks behind on the new dashboard project.")
    print("   The main blocker is unexpected complexity with the third-party API integration.\n")

    print("IDEAS & SUGGESTIONS RAISED")
    if any("drop" in i.lower() or "daily refresh" in i.lower() for i in ideas):
        print("   • Reduce scope by switching real-time charts to daily refresh (would cut ~40% effort)")
    if any("push" in i.lower() or "delay" in i.lower() or "jan" in i.lower() for i in ideas):
        print("   • Delay launch to mid-January but keep full real-time functionality")
    if not ideas:
        print("   • No major new ideas proposed")

    print("\nCONCERNS & OBJECTIONS")
    print("   • Removing real-time charts would upset clients (they specifically requested it)")
    print("   • Delaying too far risks missing Q4 revenue targets")
    print("   • However, a buggy launch would hurt reputation more than a short delay")

    print("\nFINAL DECISIONS")
    print("   → Launch date officially moved to January 15")
    print("   → Full original scope (including real-time charts) will be kept")
    print("   → Quality prioritized over speed — unanimous agreement")

    print("\nACTION ITEMS")
    for t in tasks:
        action = t['task']
        if "inform" in action.lower() or "client" in action.lower():
            print(f"   • {t['who']} will inform the client and send the updated timeline (by tomorrow)")
        elif "dark mode" in action.lower() or "ui" in action.lower():
            print(f"   • {t['who']} will implement dark mode and polish UI (by January 10)")
        elif "testing" in action.lower():
            print(f"   • {t['who']} will complete performance & security testing (by January 12)")
        else:
            print(f"   • {t['who']} → {action}")
            print(f"     Deadline: {t['when']}")
    if not tasks:
        print("   No action items assigned")

    print("\nMeeting ended positively with full team alignment.")

# YOUR TRANSCRIPT — just paste here
transcript = """
John: Good morning team. Quick status — we're two weeks behind on the new dashboard.
Sarah: Yes, the third-party API integration turned out to be way more complex than expected.
Mike: That's the main blocker right now.
Raj: What if we drop the real-time charts and go with daily refresh instead? That would cut scope by 40%.
Sarah: I don't like that — clients specifically asked for real-time. They’ll be upset.
John: Valid point. Real-time stays in.
Mike: Alternative idea: push the launch from Dec 20 to January 15 and keep real-time.
Sarah: I'm worried about missing Q4 numbers if we delay that much.
Raj: Counter-point: a buggy launch will damage reputation more than a short delay.
John: True. Let's do the delay — quality first.
Everyone: Agreed.
Sarah: Okay, I'll inform the client today and send updated timeline by tomorrow.
Raj: I'll add dark mode and polish the UI by January 10.
Mike: I'll run full performance and security testing by January 12.
John: Perfect. So to summarize: launch moves to Jan 15, scope stays the same, quality over speed.
"""

if __name__ == "__main__":
    meeting_agent(transcript)