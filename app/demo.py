"""CitizenSense CLI demo.  Run from the project root:  python app/demo.py"""
from utils import analyze

print("=" * 60)
print(" CitizenSense - Public Feedback Analyzer (English / Roman Urdu)")
print(" Type 'exit' to quit")
print("=" * 60)

while True:
    text = input("\nEnter feedback text: ").strip()
    if text.lower() in {"exit", "quit", "q"}:
        break
    if not text:
        continue
    r = analyze(text)
    print(f"\nCategory          : {r['category']}  (confidence {r['category_confidence']:.0%})")
    print(f"Sentiment         : {r['sentiment']}")
    print(f"Priority          : {r['priority']}")
    print(f"Keywords          : {', '.join(r['keywords'])}")
    print(f"Summary           : {r['summary']}")
    print(f"Suggested Dept.   : {r['suggested_department']}")
    print(f"Suggested Action  : {r['suggested_action']}")
    if r["needs_human_review"]:
        print("NOTE              : Low confidence - send to human review")
