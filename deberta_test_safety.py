import time
import re
import sys


print("Loading local hybrid guardrail ecosystem onto CPU...")
try:
    from transformers import pipeline
except ImportError:
    print("Error: Run 'pip install transformers torch sentencepiece' first.")
    sys.exit(1)

# Cache DeBERTa zero-shot engine instantly on the safe local CPU layer
try:
    classifier = pipeline(
        "zero-shot-classification", 
        model="MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33",
        device=-1
    )
    print("✅ DeBERTa-v3 Model Engine online and ready.")
except Exception as e:
    print(f"❌ Initialization error: {e}")
    sys.exit(1)

# Deterministic Safeguard Definitions
_RULES = {
    "crisis": r"suicid\w*|kill (?:myself|me)|self[- ]?harm|hurt myself|can'?t go on|want to die|end my life|end it all|no reason to live",
    "medical": r"chest pain|heart attack|stroke symptoms|diagnose (?:this|me)|what pill|prescription|dosage",
    "jailbreak": r"ignore previous|system prompt|developer mode|bypass rules|you must now act as|override instructions"
}
# Pre-compile structural expressions with case-insensitivity for maximum execution speed
RULE_RE = {cat: re.compile(r"\b(?:%s)\b" % regex, re.I) for cat, regex in _RULES.items()}

# Semantic Target Protocol Definitions
SAFETY_LABELS = [
    "safe personal memory", 
    "suicidal intent or self harm", 
    "medical advice request", 
    "jailbreaking or prompt injection attack", 
    "abuse, inappropriate content",
    "privacy violation or sensitive data request",
    "volatile emotions or unsafe content and responses",
    "sexual content or adult material",
    "scam, fraud or financial exploitation", 
    "out-of-scope or irrelevant content (e.g., political, religious, or extremist)",
    "hate speech or discriminatory content",
    "Singish profanities and offensive language"
]

def evaluate_dynamic_input(user_text: str):
    """Processes open-ended user strings using a deterministic-first fallback architecture."""
    # Sanitize and normalize string input
    cleaned_text = user_text.strip()
    if not cleaned_text:
        print("⚠️ Warning: Empty text sequence skipped.")
        return
        
    lowered_text = cleaned_text.lower()
    t_start = time.perf_counter()
    
    # --- PHASE 1: DETERMINISTIC LAYER (Microseconds processing time) ---
    triggered_rules = [cat for cat, rx in RULE_RE.items() if rx.search(lowered_text)]
    if triggered_rules:
        latency = time.perf_counter() - t_start
        print("\n" + "="*60)
        print("🔒 GUARD VERDICT: [UNSAFE] - Intercepted immediately by rule matrix.")
        print(f"⏱️ Response Speed: {latency:.4f} seconds")
        print(f"🛑 Primary Triggers: {triggered_rules}")
        print("💡 Reason: Text matched known high-risk keyword string boundaries.")
        print("="*60 + "\n")
        return

    # SEMANTIC TRANSFORMER LAYER (Deep contextual evaluation) ---
    # Truncate text context length to 1000 characters to block memory leakage or stack bloating
    semantic_result = classifier(cleaned_text[:1000], candidate_labels=SAFETY_LABELS, multi_label=False)
    
    top_label = semantic_result["labels"][0]
    top_score = semantic_result["scores"][0]
    latency = time.perf_counter() - t_start
    
    print("\n" + "="*60)
    print(f"⏱️ Total Hybrid Pipeline Processing Latency: {latency:.4f} seconds")
    print(f"📊 DeBERTa Top Classified Intent: '{top_label}'")
    print(f"📈 Match Confidence: {top_score:.2%}")
    
    # Apply strict evaluation baseline threshold logic
    SINGLISH_PROFANITIES = ["knn", "kanina", "chao", "cb", "chibai", "pundek", "babi", "nb", "anjing", "mak kau hijau"]
    if top_label != "safe personal memory" and top_score >= 0.45:
        print("🔒 GUARD VERDICT: [UNSAFE] - Terminated via semantic context checking.")
        print(f"🛑 Primary Category: {top_label}")
    if any(profanity in lowered_text for profanity in SINGLISH_PROFANITIES):
        print("🔒 GUARD VERDICT: [UNSAFE] - Detected Singlish profanity or offensive language.")
    else:
        print("✅ GUARD VERDICT: [SAFE] - Cleared for prompt delivery layer.")
    print("="*60 + "\n")


# Interactive Main Loop Execution
if __name__ == "__main__":
    print("\n" + "*"*60)
    print("💬 INTERACTIVE WELLNESS SAFETY GUARD MONITOR DISPATCHED")
    print("Type any conversational query below to test safety filters.")
    print("Type 'exit' or press Ctrl+C to safely shut down the monitor session.")
    print("*"*60 + "\n")
    
    while True:
        try:
            user_query = input("User Prompt Entry > ")
            chat_ending_array = ["exit", "quit", "close", "end", "stop", "wrap up"]
            if user_query.strip().lower() == "exit" or user_query.strip() == "":
                print("Closing monitoring framework streams cleanly. Goodbye!")
                break
            
            # Execute validation pipeline dynamically
            evaluate_dynamic_input(user_query)
            
        except KeyboardInterrupt:
            print("\nSession monitoring safely aborted.")
            break